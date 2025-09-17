from google import genai
from google.genai.types import HttpOptions

client = genai.Client(http_options=HttpOptions(api_version="v1"))
response = client.models.generate_content(
    model="gemini-2.0-flash",
    contents="How does AI work?",
)
print(response.text)
# Example response:
# Okay, let's break down how AI works. It's a broad field, so I'll focus on the ...
#
# Here's a simplified overview:
# ...
#fe22a0830fe92f70583ffbcfd3fe22a0830fe92f70583ffbcfd3010436f342c664	010436f342c664	
#GOOGLE_API_KEYcurl "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent" \
  #-H "x-goog-api-key: $GEMINI_API_KEY" \
  #-H 'Content-Type: application/json' \
  #-X POST \
  #-d '{
    #"contents": [
      #{
        #"parts": [
          #{
            #"text": "Explain how AI works in a single paragraph."
          #}
        #]
      #}
    #]
  #}'