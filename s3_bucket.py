import boto3
from botocore.config import Config
from typing import cast

# Annotations
from mypy_boto3_s3 import S3Client

from dotenv import load_dotenv
import os

load_dotenv()

endpoint_url=os.environ.get("ENDPOINT_URL", "http://localhost:8333")

s3 = cast(S3Client, boto3.client(
    "s3",
    endpoint_url=endpoint_url,
    aws_access_key_id="admin",
    aws_secret_access_key="change-me-secret",
    region_name="ap-south-1",
    config=Config(
        signature_version="s3v4",
        s3={"addressing_style": "path"}
    )
))

print(s3.list_buckets(Prefix="documents"))
# print(s3.create_bucket(Bucket="documents"))
user_id="arsh"
file_name="credit-card-policy.pdf"
print(s3.upload_file(
    Filename=file_name,
    Bucket="documents",
    Key=f"{user_id}/documents/{file_name}"
))

print(s3.download_file(
    Bucket="documents",
    Filename="test.pdf",
    Key=f"{user_id}/documents/{file_name}"
))