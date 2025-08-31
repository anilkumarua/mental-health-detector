import os
import pickle
import base64
import csv
from datetime import datetime
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request
from googleapiclient.discovery import build
from transformers import pipeline

# The scope we need for read-only access
SCOPES = ['https://www.googleapis.com/auth/gmail.readonly']

def get_credentials():
    creds = None
    # The file token.pickle stores the user's access and refresh tokens
    if os.path.exists('token.pickle'):
        with open('token.pickle', 'rb') as token:
            creds = pickle.load(token)
    
    # If there are no (valid) credentials available, let the user log in.
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(
                'credentials.json', SCOPES)
            creds = flow.run_local_server(port=0)
        # Save the credentials for the next run
        with open('token.pickle', 'wb') as token:
            pickle.dump(creds, token)
    return creds

def main():
    creds = get_credentials()
    service = build('gmail', 'v1', credentials=creds)
    
    # Initialize the emotion classification pipeline from Hugging Face with truncation
    classifier = pipeline("text-classification", model="j-hartmann/emotion-english-distilroberta-base", truncation=True, max_length=512, top_k=None)
    
    # Call the Gmail API to get a list of messages
    results = service.users().messages().list(userId='me', labelIds=['INBOX'], maxResults=10).execute()
    messages = results.get('messages', [])

    if not messages:
        print('No messages found.')
    else:
        print('Messages found. Analyzing emotions...')

        # Open the CSV file in append mode
        with open('sentiment_data.csv', 'a', newline='', encoding='utf-8') as csvfile:
            fieldnames = ['timestamp', 'message_id', 'subject', 'sender', 'emotion_label', 'emotion_score']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

            # Write the header if the file is new
            if csvfile.tell() == 0:
                writer.writeheader()
        
            for message in messages:
                # Get the full content of each message
                msg = service.users().messages().get(userId='me', id=message['id'], format='full').execute()
                
                # Extract headers for subject and sender
                headers = msg['payload']['headers']
                subject = next((header['value'] for header in headers if header['name'] == 'Subject'), 'No Subject')
                sender = next((header['value'] for header in headers if header['name'] == 'From'), 'No Sender')

                # Extract the email body
                body = ''
                if 'parts' in msg['payload']:
                    for part in msg['payload']['parts']:
                        if part['mimeType'] == 'text/plain' and 'data' in part['body']:
                            data = part['body']['data']
                            body = base64.urlsafe_b64decode(data).decode('utf-8')
                            break
                elif 'body' in msg['payload'] and 'data' in msg['payload']['body']:
                    data = msg['payload']['body']['data']
                    body = base64.urlsafe_b64decode(data).decode('utf-8')
                
                # Filter out irrelevant emails (e.g., promotional mailers)
                if any(s in sender.lower() for s in ['simplilearn', 'kaggle', 'makemytrip', 'noreply', 'updates']):
                    print(f"Skipping promotional email from: {sender}")
                    continue

                # Classify the emotion of the email body
                emotion_label = 'neutral'
                emotion_score = 0.0
                if body:
                    try:
                        emotion_result = classifier(body)
                        # The classifier returns a nested list. We access the first dictionary in the inner list.
                        if emotion_result and emotion_result[0]:
                            emotion_label = emotion_result[0][0]['label']
                            emotion_score = emotion_result[0][0]['score']
                    except Exception as e:
                        print(f"An error occurred during emotion classification: {e}")
                        emotion_label = 'error'
                        emotion_score = 0.0

                # Write the data to a new row in the CSV file
                writer.writerow({
                    'timestamp': datetime.fromtimestamp(int(msg['internalDate']) / 1000).strftime('%Y-%m-%d %H:%M:%S'),
                    'message_id': msg['id'],
                    'subject': subject,
                    'sender': sender,
                    'emotion_label': emotion_label,
                    'emotion_score': emotion_score
                })
        
        print("\nData successfully written to sentiment_data.csv")
        print("Run 'python analyze_sentiment.py' to see the visualization.")

if __name__ == '__main__':
    main()