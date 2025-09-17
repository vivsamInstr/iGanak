from google.cloud import aiplatform
from google.oauth2 import service_account
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Initialize Vertex AI
credentials = service_account.Credentials.from_service_account_file(
    os.getenv("GOOGLE_APPLICATION_CREDENTIALS"),
    scopes=["https://www.googleapis.com/auth/cloud-platform"]
)

aiplatform.init(
    project=os.getenv("GCP_PROJECT_ID"),
    location=os.getenv("GCP_REGION"),
    credentials=credentials
)

# List available models
try:
    models = aiplatform.Model.list()
    print("\nAvailable models in your project:")
    for model in models:
        print(f"- {model.display_name} ({model.name})")
except Exception as e:
    print(f"Error listing models: {e}")
    print("\nTroubleshooting steps:")
    print("1. Make sure the 'Vertex AI API' is enabled in your GCP project.")
    print("   Enable it at: https://console.cloud.google.com/apis/api/aiplatform.googleapis.com/overview")
    print("2. Verify your service account has the 'AI Platform Developer' role")
    print("3. Check if the model is available in your region: https://cloud.google.com/vertex-ai/generative-ai/docs/learn/models")
