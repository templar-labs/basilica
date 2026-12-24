#!/usr/bin/env python3
"""
Health Check Example for Templar SDK
"""

from tplr import TemplarClient


def main():
    # Initialize client using environment variables
    # BASILICA_API_URL and BASILICA_API_TOKEN
    client = TemplarClient()

    # Or initialize with explicit configuration
    # client = TemplarClient(
    #     base_url="https://api.basilica.ai",
    #     api_key="basilica_..."  # Your token from 'tplr tokens create'
    # )
    
    # Perform health check
    response = client.health_check()
    
    # Access response fields
    print(f"Status: {response.status}")
    print(f"Version: {response.version}")
    print(f"Timestamp: {response.timestamp}")


if __name__ == "__main__":
    main()