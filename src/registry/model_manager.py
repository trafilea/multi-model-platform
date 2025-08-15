"""
Multi-model management platform
"""
import os
import json
import hashlib
from typing import Dict, Any, List, Optional
from datetime import datetime
from enum import Enum
import boto3
import psycopg2
from psycopg2.extras import RealDictCursor
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelStatus(Enum):
    PENDING = "pending"
    VALIDATED = "validated"
    APPROVED = "approved"
    DEPLOYED = "deployed"
    DEPRECATED = "deprecated"

class ModelPlatform:
    """Platform for managing multiple ML models"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.s3_client = boto3.client('s3')
        self.sagemaker = boto3.client('sagemaker')
        self.db_conn = None
        
        self._initialize_db()
    
    def _initialize_db(self):
        """Initialize database connection and schema"""
        
        self.db_conn = psycopg2.connect(
            host=self.config['db_host'],
            port=self.config['db_port'],
            database=self.config['db_name'],
            user=self.config['db_user'],
            password=self.config['db_password']
        )
        
        # Create tables if not exist
        with self.db_conn.cursor() as cursor:
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS models (
                    model_id VARCHAR(255) PRIMARY KEY,
                    model_name VARCHAR(255) NOT NULL,
                    version VARCHAR(50) NOT NULL,
                    framework VARCHAR(50),
                    algorithm VARCHAR(100),
                    metrics JSONB,
                    metadata JSONB,
                    status VARCHAR(50) DEFAULT 'pending',
                    s3_uri TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    created_by VARCHAR(255),
                    UNIQUE(model_name, version)
                );
                
                CREATE TABLE IF NOT EXISTS deployments (
                    deployment_id SERIAL PRIMARY KEY,
                    model_id VARCHAR(255) REFERENCES models(model_id),
                    endpoint_name VARCHAR(255) NOT NULL,
                    endpoint_type VARCHAR(50),
                    instance_type VARCHAR(50),
                    instance_count INTEGER,
                    deployed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    is_active BOOLEAN DEFAULT TRUE
                );
                
                CREATE TABLE IF NOT EXISTS model_metrics (
                    metric_id SERIAL PRIMARY KEY,
                    model_id VARCHAR(255) REFERENCES models(model_id),
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    latency_p50 FLOAT,
                    latency_p99 FLOAT,
                    requests INTEGER,
                    errors INTEGER
                );
            """)
            self.db_conn.commit()
    
    def register_model(
        self,
        model_name: str,
        version: str,
        model_path: str,
        framework: str,
        metrics: Dict[str, Any],
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """Register a new model"""
        
        # Generate model ID
        model_id = self._generate_model_id(model_name, version)
        
        # Upload model to S3
        s3_uri = self._upload_model(model_path, model_id)
        
        # Save to database
        with self.db_conn.cursor() as cursor:
            cursor.execute("""
                INSERT INTO models (
                    model_id, model_name, version, framework,
                    metrics, metadata, s3_uri, created_by
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            """, (
                model_id,
                model_name,
                version,
                framework,
                json.dumps(metrics),
                json.dumps(metadata or {}),
                s3_uri,
                'system'
            ))
            self.db_conn.commit()
        
        logger.info(f"Model registered: {model_id}")
        return model_id
    
    def deploy_multi_model_endpoint(
        self,
        endpoint_name: str,
        model_ids: List[str],
        instance_type: str = "ml.m5.xlarge",
        instance_count: int = 1
    ) -> Dict[str, Any]:
        """Deploy multiple models to a single endpoint"""
        
        # Verify models exist
        models = self._get_models(model_ids)
        
        # Create SageMaker model
        model_name = f"multi-model-{endpoint_name}"
        
        self.sagemaker.create_model(
            ModelName=model_name,
            PrimaryContainer={
                'Image': self._get_container_image(models[0]['framework']),
                'ModelDataUrl': f"s3://{self.config['model_bucket']}/models/",
                'Mode': 'MultiModel'
            },
            ExecutionRoleArn=self.config['sagemaker_role']
        )
        
        # Create endpoint configuration
        config_name = f"{endpoint_name}-config"
        
        self.sagemaker.create_endpoint_config(
            EndpointConfigName=config_name,
            ProductionVariants=[{
                'VariantName': 'AllTraffic',
                'ModelName': model_name,
                'InitialInstanceCount': instance_count,
                'InstanceType': instance_type
            }]
        )
        
        # Create endpoint
        response = self.sagemaker.create_endpoint(
            EndpointName=endpoint_name,
            EndpointConfigName=config_name
        )
        
        # Record deployment
        for model_id in model_ids:
            with self.db_conn.cursor() as cursor:
                cursor.execute("""
                    INSERT INTO deployments (
                        model_id, endpoint_name, endpoint_type,
                        instance_type, instance_count
                    ) VALUES (%s, %s, %s, %s, %s)
                """, (
                    model_id,
                    endpoint_name,
                    'multi-model',
                    instance_type,
                    instance_count
                ))
                
                # Update model status
                cursor.execute("""
                    UPDATE models SET status = %s WHERE model_id = %s
                """, ('deployed', model_id))
                
            self.db_conn.commit()
        
        return {
            'endpoint_name': endpoint_name,
            'endpoint_arn': response['EndpointArn'],
            'models_deployed': len(model_ids)
        }
    
    def get_model_metrics(self, model_id: str) -> List[Dict[str, Any]]:
        """Get metrics for a model"""
        
        with self.db_conn.cursor(cursor_factory=RealDictCursor) as cursor:
            cursor.execute("""
                SELECT * FROM model_metrics
                WHERE model_id = %s
                ORDER BY timestamp DESC
                LIMIT 100
            """, (model_id,))
            
            return cursor.fetchall()
    
    def _generate_model_id(self, model_name: str, version: str) -> str:
        """Generate unique model ID"""
        
        unique_string = f"{model_name}-{version}-{datetime.utcnow().isoformat()}"
        return hashlib.sha256(unique_string.encode()).hexdigest()[:16]
    
    def _upload_model(self, model_path: str, model_id: str) -> str:
        """Upload model to S3"""
        
        bucket = self.config['model_bucket']
        key = f"models/{model_id}/model.tar.gz"
        
        self.s3_client.upload_file(model_path, bucket, key)
        
        return f"s3://{bucket}/{key}"
    
    def _get_models(self, model_ids: List[str]) -> List[Dict[str, Any]]:
        """Get models by IDs"""
        
        with self.db_conn.cursor(cursor_factory=RealDictCursor) as cursor:
            cursor.execute("""
                SELECT * FROM models WHERE model_id = ANY(%s)
            """, (model_ids,))
            
            return cursor.fetchall()
    
    def _get_container_image(self, framework: str) -> str:
        """Get container image for framework"""
        
        images = {
            'tensorflow': '763104351884.dkr.ecr.us-east-1.amazonaws.com/tensorflow-inference:latest',
            'pytorch': '763104351884.dkr.ecr.us-east-1.amazonaws.com/pytorch-inference:latest',
            'xgboost': '683313688378.dkr.ecr.us-east-1.amazonaws.com/sagemaker-xgboost:latest',
            'sklearn': '683313688378.dkr.ecr.us-east-1.amazonaws.com/sagemaker-scikit-learn:latest'
        }
        
        return images.get(framework, images['sklearn'])

def main():
    """Main entry point"""
    
    import yaml
    
    # Load configuration
    with open('configs/platform_config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Initialize platform
    platform = ModelPlatform(config)
    
    # Example: Register and deploy models
    model_ids = []
    
    # Register multiple models
    for i in range(3):
        model_id = platform.register_model(
            model_name=f"model_{i}",
            version="1.0.0",
            model_path=f"/tmp/model_{i}.tar.gz",
            framework="xgboost",
            metrics={'accuracy': 0.95, 'f1': 0.93}
        )
        model_ids.append(model_id)
    
    # Deploy to multi-model endpoint
    result = platform.deploy_multi_model_endpoint(
        endpoint_name="multi-model-endpoint",
        model_ids=model_ids
    )
    
    print(f"Deployment result: {result}")

if __name__ == '__main__':
    main()
