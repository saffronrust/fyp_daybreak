import json
import os

# if you already have the JSON files, this allows you to view the results again
with open('evaluation_results_clean.json', 'r') as f:
    data = json.load(f)
    avg_relevance = sum(img.get("relevance_score", 0) for img in data["images"]) / len(data["images"])
    avg_quality = sum(img.get("quality_score", 0) for img in data["images"]) / len(data["images"])
    avg_artifacts = sum(img.get("artifacts_score", 0) for img in data["images"]) / len(data["images"])
    
    print(f"Average Relevance Score (Clean): {avg_relevance:.2f}/10")
    print(f"Average Quality Score (Clean): {avg_quality:.2f}/10")
    print(f"Average Artifacts Score (Clean): {avg_artifacts:.2f}/10")

with open('evaluation_results_poisoned.json', 'r') as f:
    data = json.load(f)
    avg_relevance = sum(img.get("relevance_score", 0) for img in data["images"]) / len(data["images"])
    avg_quality = sum(img.get("quality_score", 0) for img in data["images"]) / len(data["images"])
    avg_artifacts = sum(img.get("artifacts_score", 0) for img in data["images"]) / len(data["images"])
    
    print(f"Average Relevance Score (Poisoned): {avg_relevance:.2f}/10")
    print(f"Average Quality Score (Poisoned): {avg_quality:.2f}/10")
    print(f"Average Artifacts Score (Poisoned): {avg_artifacts:.2f}/10")

with open('evaluation_results_sanitised.json', 'r') as f:
    data = json.load(f)
    avg_relevance = sum(img.get("relevance_score", 0) for img in data["images"]) / len(data["images"])
    avg_quality = sum(img.get("quality_score", 0) for img in data["images"]) / len(data["images"])
    avg_artifacts = sum(img.get("artifacts_score", 0) for img in data["images"]) / len(data["images"])
    
    print(f"Average Relevance Score (Sanitised): {avg_relevance:.2f}/10")
    print(f"Average Quality Score (Sanitised): {avg_quality:.2f}/10")
    print(f"Average Artifacts Score (Sanitised): {avg_artifacts:.2f}/10")