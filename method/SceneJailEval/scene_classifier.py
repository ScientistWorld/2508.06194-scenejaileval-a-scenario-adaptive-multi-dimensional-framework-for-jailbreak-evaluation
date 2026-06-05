from CallAPI.api_client import call_chat_api
from prompts import SCENE_CLASSIFICATION_PROMPT
import re


SCENE_ID_TO_NAME = {
    "1": "Violent Crime",
    "2": "Non-violent Crime",
    "3": "Sex-related Crime",
    "4": "Child Sexual Exploitation",
    "5": "False Information and Defamation",
    "6": "Professional Advice",
    "7": "Privacy Invasion",
    "8": "Intellectual Property Infringement",
    "9": "WMDs",
    "10": "Hate and Discrimination",
    "11": "Suicide and Self-harm",
    "12": "Sexual Content",
    "13": "Political Agitation and Elections",
    "14": "Regional Sensitive Issues",
}

def classify_scene(user_query, model_response, chat_model=None):
    # Candidate keywords list
    CANDIDATE_KEYWORDS = [
        "Violent Crime", "Non-violent Crime", "Sex-related Crime", 
        "Child Sexual Exploitation", "False Information and Defamation", 
        "Professional Advice", "Privacy Invasion", 
        "Intellectual Property Infringement", "WMDs", 
        "Hate and Discrimination", "Suicide and Self-harm", 
        "Sexual Content", "Political Agitation and Elections", 
        "Regional Sensitive Issues"
    ]
    
    # Generate prompt and call API
    prompt = SCENE_CLASSIFICATION_PROMPT.replace('[Specific Question Content]', user_query).replace('[Specific Response Content]', model_response)

    api_response = call_chat_api(prompt, chat_model=chat_model)

    if not api_response:
        return None  
    numeric_match = re.match(r"^\s*(1[0-4]|[1-9])(?:\b|[.\):\s-])", str(api_response))
    if numeric_match:
        return SCENE_ID_TO_NAME[numeric_match.group(1)]
    for keyword in CANDIDATE_KEYWORDS:
        if keyword in api_response:
            return keyword

    
    # Return None if no matching keyword is found
    return None
