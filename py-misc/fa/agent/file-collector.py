import streamlit as st
import os
import uuid
import json
from pathlib import Path
from dotenv import load_dotenv
from google.cloud import storage
from google.oauth2 import service_account
from vertexai.generative_models import GenerativeModel
import vertexai

# --- Load Environment Variables ---
load_dotenv()

# --- CONFIGURATION ---
GCP_PROJECT_ID = os.getenv("GCP_PROJECT_ID")
GCP_REGION = os.getenv("GCP_REGION")
GCS_BUCKET_NAME = os.getenv("GCS_BUCKET_NAME")
GEMINI_MODEL_NAME = os.getenv("GEMINI_MODEL_NAME", "gemini-1.0-pro-001")
SERVICE_ACCOUNT_PATH = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")

# Validate required environment variables
missing_vars = []
for var in ["GCP_PROJECT_ID", "GCP_REGION", "GCS_BUCKET_NAME", "GOOGLE_APPLICATION_CREDENTIALS"]:
    if not os.getenv(var):
        missing_vars.append(var)

if missing_vars:
    raise ValueError(f"Missing required environment variables: {', '.join(missing_vars)}")

# Load service account credentials
try:
    credentials = service_account.Credentials.from_service_account_file(
        SERVICE_ACCOUNT_PATH,
        scopes=["https://www.googleapis.com/auth/cloud-platform"]
    )
    
    # Initialize Vertex AI with service account
    vertexai.init(
        project=GCP_PROJECT_ID,
        location=GCP_REGION,
        credentials=credentials
    )
    
except Exception as e:
    st.error(f"Failed to initialize GCP services: {str(e)}")
    st.stop()
model = GenerativeModel(GEMINI_MODEL_NAME)

# --- UTILITY FUNCTIONS ---
def upload_to_gcs(bucket_name, source_file, destination_blob_name):
    """Uploads a file to a Google Cloud Storage bucket using service account."""
    storage_client = storage.Client(credentials=credentials)
    bucket = storage_client.bucket(bucket_name)
    blob = bucket.blob(destination_blob_name)
    blob.upload_from_filename(source_file)
    return f"gs://{bucket_name}/{destination_blob_name}"

def download_from_gcs(gcs_uri):
    """Download a file from Google Cloud Storage."""
    from google.cloud import storage
    import tempfile
    import os
    
    # Parse GCS URI
    if not gcs_uri.startswith('gs://'):
        raise ValueError(f"Invalid GCS URI: {gcs_uri}")
    
    path_parts = gcs_uri[5:].split('/', 1)
    bucket_name = path_parts[0]
    blob_name = path_parts[1] if len(path_parts) > 1 else ''
    
    # Initialize client and get bucket
    storage_client = storage.Client(credentials=credentials)
    bucket = storage_client.bucket(bucket_name)
    blob = bucket.blob(blob_name)
    
    # Create a temporary file to store the content
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(blob_name)[1])
    try:
        # Download the file content
        blob.download_to_filename(temp_file.name)
        
        # Read the content based on file type
        file_extension = os.path.splitext(blob_name)[1].lower()
        
        if file_extension == '.pdf':
            import PyPDF2
            with open(temp_file.name, 'rb') as f:
                pdf_reader = PyPDF2.PdfReader(f)
                content = "\n".join([page.extract_text() for page in pdf_reader.pages if page.extract_text()])
        elif file_extension in ['.xlsx', '.xls']:
            import pandas as pd
            df = pd.read_excel(temp_file.name)
            content = df.to_string()
        elif file_extension == '.csv':
            import pandas as pd
            df = pd.read_csv(temp_file.name)
            content = df.to_string()
        elif file_extension == '.txt':
            with open(temp_file.name, 'r', encoding='utf-8') as f:
                content = f.read()
        else:
            # For unsupported file types, just return the file name
            content = f"[Content of {os.path.basename(blob_name)} could not be extracted]"
            
        return content[:10000]  # Limit content to first 10,000 characters to avoid token limits
        
    except Exception as e:
        print(f"Error processing file {gcs_uri}: {str(e)}")
        return f"[Error processing file: {str(e)}]"
    finally:
        # Clean up the temporary file
        try:
            temp_file.close()
            os.unlink(temp_file.name)
        except:
            pass

def analyze_file_with_gemini(file_uri, file_name):
    """Uses a Gemini model to analyze a file's relevance for a financial audit."""
    # Download and read the file content
    file_content = download_from_gcs(file_uri)
    
    prompt_template = """
    You are an AI financial auditor. A user has uploaded a file titled "{file_name}" with the following content:
    
    --- START OF FILE CONTENT ---
    {file_content}
    --- END OF FILE CONTENT ---
    
    Here are the key documents needed for a financial audit:
    - Balance Sheet
    - Income Statement (Profit & Loss Statement)
    - Statement of Cash Flows
    - General Ledger
    - Accounts Receivable & Payable Aging Reports
    - Bank Statements
    - Fixed Asset Register
    - Inventory Reports
    - Purchase and Sales Invoices

    **Instructions:**
    1.  **Relevance Check:** Based on the file name and content, is this file relevant for a financial audit?
    2.  **Document Type:** What type of financial document is this?
    3.  **Key Information:** Extract any key financial information (amounts, dates, account names, etc.)
    4.  **Missing Files:** What essential financial audit documents are potentially still missing from the list above?
    
    **Response Format:** you must respond with a raw, valid JSON object and nothing else. No extra text, no markdown, no conversational fillers, and no code block. The JSON object must contain the following keys:
    - `is_relevant`: boolean (true if relevant, false if not)
    - `document_type`: string (type of financial document)
    - `relevance_reason`: string (a brief explanation)
    - `key_information`: object (key-value pairs of important information)
    - `missing_files`: list of strings (list of documents from the above list that are still missing)
    
    Example response:
    {{
        "is_relevant": true,
        "document_type": "Accounts Payable Aging Report",
        "relevance_reason": "The file contains accounts payable aging information which is crucial for audit.",
        "key_information": {{
            "report_date": "2023-12-31",
            "total_payable": 125000.00,
            "vendor_count": 42
        }},
        "missing_files": ["Balance Sheet", "Income Statement"]
    }}
    
    **IMPORTANT:** Your entire response must be a single, valid JSON object. Do not include any text before or after the JSON, and do not wrap it in a code block or any other characters.
    """
    
    prompt = prompt_template.format(file_name=file_name, file_content=file_content)
    print("\n=== Sending to Gemini ===")
    print(f"File: {file_name}")
    print(f"Preview of content (first 500 chars): {file_content[:500]}...")
    
    try:
        response = model.generate_content(
            prompt,
            generation_config={"temperature": 0.2}
        )
        print("\n=== Gemini Response ===")
        print(response.text)
        return response.text
    except Exception as e:
        error_msg = f"Error generating content: {str(e)}"
        print(error_msg)
        return json.dumps({
            "is_relevant": False,
            "document_type": "Unknown",
            "relevance_reason": f"Error analyzing file: {str(e)}",
            "key_information": {},
            "missing_files": []
        })

# --- STREAMLIT APPLICATION ---
st.title("iGanak AI Audit Agent")

# Initialize chat history and state variables
if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.messages.append({"role": "assistant", "content": "Hello! I am your AI assistant for financial audits. Please upload your accounting files."})

# Initialize the file processing flag
if "file_processed" not in st.session_state:
    st.session_state.file_processed = False

# Display chat messages from history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- File Uploader and Processing Logic ---
uploaded_file = st.file_uploader("Upload an accounting file...", type=["csv", "xlsx", "pdf", "docx", "txt"])

# Only process the file if it's new and hasn't been processed yet
if uploaded_file is not None and not st.session_state.file_processed:
    st.session_state.messages.append({"role": "user", "content": f"I have uploaded a file: {uploaded_file.name}"})
    with st.chat_message("user"):
        st.markdown(f"I have uploaded a file: {uploaded_file.name}")
    
    # Save the file to a temporary location
    temp_dir = "temp_uploads"
    os.makedirs(temp_dir, exist_ok=True)
    temp_file_path = os.path.join(temp_dir, uploaded_file.name)
    with open(temp_file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    # Upload to GCS
    unique_id = uuid.uuid4().hex
    gcs_blob_name = f"audit_files/{unique_id}_{uploaded_file.name}"
    gcs_uri = upload_to_gcs(GCS_BUCKET_NAME, temp_file_path, gcs_blob_name)
    
    # Clean up the temporary file
    os.remove(temp_file_path)

    # Proceed to AI check
    st.session_state.last_uploaded_gcs_uri = gcs_uri
    st.session_state.file_processed = True  # Set the flag to true
    st.rerun()

# --- AI Response Logic ---
if "last_uploaded_gcs_uri" in st.session_state:
    gcs_uri = st.session_state.last_uploaded_gcs_uri
    file_name = os.path.basename(gcs_uri)

    with st.spinner("Analyzing your file..."):
        try:
            ai_response_text = analyze_file_with_gemini(gcs_uri, file_name)
            
            # Parse the JSON response, handling markdown code blocks
            try:
                # Try to parse directly first
                try:
                    ai_response = json.loads(ai_response_text)
                except json.JSONDecodeError:
                    # If direct parse fails, try to extract JSON from markdown code blocks
                    import re
                    # Match JSON inside ```json ... ``` or ``` ... ```
                    json_match = re.search(r'```(?:json\n)?(.*?)```', ai_response_text, re.DOTALL)
                    if json_match:
                        json_str = json_match.group(1).strip()
                        ai_response = json.loads(json_str)
                    else:
                        # If no code blocks found, try to parse the whole text as JSON
                        ai_response = json.loads(ai_response_text)
            except Exception as e:
                # If we still can't parse it, show the raw response
                st.session_state.messages.append({"role": "assistant", "content": f"Analysis result for `{file_name}`:\n\n{ai_response_text}"})
                with st.chat_message("assistant"):
                    st.markdown(f"Analysis result for `{file_name}`:")
                    st.text(ai_response_text)
                raise Exception(f"Error parsing response: {str(e)}\n\nResponse was:\n{ai_response_text}")
            
            # Extract information with defaults
            document_type = ai_response.get("document_type", "Unknown Document Type")
            relevance_reason = ai_response.get("relevance_reason", "No reason provided.")
            key_info = ai_response.get("key_information", {})
            missing_files = ai_response.get("missing_files", [])
            is_relevant = ai_response.get("is_relevant", False)
            
            # Create a formatted response
            response_parts = []
            
            # Document type and relevance
            relevance_emoji = "✅" if is_relevant else "⚠️"
            response_parts.append(f"### {relevance_emoji} {document_type} - {file_name}")
            
            # Relevance reason
            response_parts.append(f"**Analysis:** {relevance_reason}")
            
            # Key information
            if key_info and isinstance(key_info, dict):
                response_parts.append("\n**Key Information:**")
                for key, value in key_info.items():
                    response_parts.append(f"- **{key}:** {value}")
            
            # Missing files
            if missing_files and isinstance(missing_files, list) and len(missing_files) > 0:
                response_parts.append("\n**Recommended Additional Documents:**")
                for file in missing_files:
                    response_parts.append(f"- {file}")
            
            # Combine all parts
            full_response = "\n".join(response_parts)
            
            # Add to chat history
            st.session_state.messages.append({"role": "assistant", "content": full_response})
            
            # Display the response
            with st.chat_message("assistant"):
                st.markdown(full_response, unsafe_allow_html=True)
            
            # Add follow-up question
            st.session_state.messages.append({"role": "assistant", "content": "Would you like to upload another file or ask a question?"})
            with st.chat_message("assistant"):
                st.markdown("Would you like to upload another file or ask a question?")

        except Exception as e:
            error_message = f"An error occurred during AI analysis: {str(e)}"
            if "last_uploaded_gcs_uri" in st.session_state:
                del st.session_state.last_uploaded_gcs_uri
            if "file_processed" in st.session_state:
                st.session_state.file_processed = False
            
            st.session_state.messages.append({"role": "assistant", "content": error_message})
            with st.chat_message("assistant"):
                st.error(error_message)

    # Reset the session state variable so the user can upload a new file
    if "last_uploaded_gcs_uri" in st.session_state:
        del st.session_state.last_uploaded_gcs_uri
    if "file_processed" in st.session_state:
        st.session_state.file_processed = False
