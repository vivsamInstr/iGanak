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

def list_available_models():
    print("\n=== Checking available models ===")
    
    # List custom models in the project
    try:
        models = aiplatform.Model.list()
        if models:
            print("\nCustom models in your project:")
            for model in models:
                print(f"- {model.display_name} ({model.name})")
        else:
            print("\nNo custom models found in your project.")
    except Exception as e:
        print(f"Error listing custom models: {e}")

    # List available publisher models
    print("\nChecking available publisher models...")
    try:
        from google.cloud.aiplatform_v1 import ModelServiceClient
        from google.cloud.aiplatform_v1.types import ListModelsRequest
        
        client = ModelServiceClient(credentials=credentials)
        parent = f"projects/{os.getenv('GCP_PROJECT_ID')}/locations/{os.getenv('GCP_REGION')}"
        
        # List Google's public models
        request = ListModelsRequest(
            parent=parent,
            filter='publisher_model_resource:google',
            order_by='display_name'
        )
        
        print("\nAvailable Google Publisher Models:")
        for model in client.list_models(request=request):
            print(f"- {model.display_name} ({model.name})")
            
    except Exception as e:
        print(f"Error listing publisher models: {e}")
        print("\nTroubleshooting steps:")
        print("1. Make sure the 'Vertex AI API' is enabled in your GCP project.")
        print("   Enable it at: https://console.cloud.google.com/apis/api/aiplatform.googleapis.com/overview")
        print("2. Verify your service account has the 'AI Platform Developer' role")
        print("3. Check if the model is available in your region: https://cloud.google.com/vertex-ai/docs/generative-ai/learn/models")

if __name__ == "__main__":
    list_available_models()
