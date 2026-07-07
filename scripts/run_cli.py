import os
import sys

# Add src directory to python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.classifier import FakeNewsClassifier

# ANSI Color Codes for premium CLI look
RESET = "\033[0m"
BOLD = "\033[1m"
RED = "\033[31m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
CYAN = "\033[36m"
WHITE = "\033[37m"

def print_banner():
    banner = f"""
{CYAN}{BOLD}=======================================================
    🕵️‍♂️  FAKE NEWS DETECTION SYSTEM - CLI INTERFACE  🕵️‍♂️
======================================================={RESET}
    """
    print(banner)

def main():
    model_path = os.path.abspath(os.path.join(
        os.path.dirname(__file__), "..", "models", "model_pipeline.joblib"
    ))
    
    print_banner()
    
    if not os.path.exists(model_path):
        print(f"{RED}{BOLD}Error: Trained model not found at {model_path}{RESET}")
        print(f"Please train a model first by running:")
        print(f"  {YELLOW}python scripts/train.py --model lr{RESET} (Logistic Regression)")
        print(f"  or")
        print(f"  {YELLOW}python scripts/train.py --model nb{RESET} (Naive Bayes)")
        sys.exit(1)
        
    try:
        print(f"{CYAN}Loading trained classifier pipeline...{RESET}")
        classifier = FakeNewsClassifier(model_path)
        print(f"{GREEN}Ready! Enter news details below to predict authenticity.{RESET}")
        print("Type 'exit' or 'quit' at any prompt to close the program.\n")
    except Exception as e:
        print(f"{RED}Error loading classifier: {e}{RESET}")
        sys.exit(1)
        
    while True:
        try:
            print(f"{WHITE}-------------------------------------------------------{RESET}")
            headline = input(f"{BOLD}News Headline (Press Enter to skip): {RESET}").strip()
            if headline.lower() in ['exit', 'quit']:
                print(f"\n{YELLOW}Exiting Fake News Detector. Goodbye!{RESET}")
                break
                
            body = input(f"{BOLD}Article Body (Required): {RESET}").strip()
            if body.lower() in ['exit', 'quit']:
                print(f"\n{YELLOW}Exiting Fake News Detector. Goodbye!{RESET}")
                break
                
            if not body:
                print(f"{YELLOW}Warning: Article body cannot be empty. Please try again.{RESET}")
                continue
                
            print(f"\n{CYAN}Analyzing text...{RESET}")
            result = classifier.predict(headline, body)
            
            label = result['label']
            confidence = result['confidence']
            probs = result['probabilities']
            
            # Print predictions in a nice card format
            print(f"\n{CYAN}{BOLD}--- ANALYSIS RESULT ---{RESET}")
            
            if label == 'REAL':
                print(f"Prediction: {GREEN}{BOLD}✅ REAL NEWS{RESET}")
            else:
                print(f"Prediction: {RED}{BOLD}🚨 FAKE NEWS (Misinformation){RESET}")
                
            print(f"Confidence: {BOLD}{confidence:.2%}{RESET}")
            
            # Probabilities distribution
            print(f"\nProbability Distribution:")
            for cls, prob in probs.items():
                bar_length = int(prob * 20)
                bar = "█" * bar_length + "░" * (20 - bar_length)
                color = GREEN if cls == 'REAL' else RED
                print(f"  {cls:<4}: {color}{bar}{RESET} {prob:.2%}")
                
            if 'warning' in result:
                print(f"\n{YELLOW}Note: {result['warning']}{RESET}")
                
            print(f"{CYAN}-------------------------------------------------------{RESET}\n")
            
        except KeyboardInterrupt:
            print(f"\n\n{YELLOW}Program interrupted. Exiting. Goodbye!{RESET}")
            break
        except Exception as e:
            print(f"{RED}An error occurred during prediction: {e}{RESET}\n")

if __name__ == "__main__":
    main()
