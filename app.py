# app.py
from flask import Flask, render_template, request, redirect, url_for
import pandas as pd
import matplotlib.pyplot as plt
import base64
from io import BytesIO
from datetime import datetime

# Initialize the Flask application
app = Flask(__name__)

# --- Visualization Logic (from analyze_sentiment.py, modified for a web app) ---

def create_emotion_graph(df):
    """
    Analyzes and visualizes emotion data, returning the graph as a base64-encoded image.
    """
    if df.empty:
        return None

    # Get a count of all emotion labels
    emotion_counts = df.groupby(df['timestamp'].dt.date)['emotion_label'].value_counts().unstack(fill_value=0)

    # Convert the index to a proper datetime for plotting
    emotion_counts.index = pd.to_datetime(emotion_counts.index)
    
    # Check if there are any negative emotions detected
    negative_emotions = ['sadness', 'anger', 'fear', 'disgust']
    has_negative_emotions = any(col in emotion_counts.columns for col in negative_emotions)
    
    # Create the plot
    plt.figure(figsize=(10, 6))
    
    if has_negative_emotions:
        # Sum up the counts of negative emotions for a single bar chart
        negative_df = emotion_counts[[col for col in negative_emotions if col in emotion_counts.columns]]
        daily_negative_emotions = negative_df.sum(axis=1)

        if not daily_negative_emotions.empty:
            daily_negative_emotions.plot(kind='bar')
            plt.title('Daily Count of Negative Emotions')
            plt.xlabel('Date')
            plt.ylabel('Number of Negative Emotions')
            plt.grid(axis='y')
            plt.xticks(rotation=45, ha='right')
            plt.tight_layout()
    else:
        # If no negative emotions are found, plot a more general overview
        emotion_counts.plot(kind='bar', stacked=True)
        plt.title('Daily Emotion Counts (General Overview)')
        plt.xlabel('Date')
        plt.ylabel('Total Count')
        plt.grid(axis='y')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()

    # Save the plot to a buffer and encode as base64
    buffer = BytesIO()
    plt.savefig(buffer, format='png')
    plt.close()
    graph_data = base64.b64encode(buffer.getvalue()).decode('utf-8')
    
    return f"data:image/png;base64,{graph_data}"

@app.route('/')
def index():
    """
    Main dashboard page. Renders the emotion graph.
    """
    try:
        df = pd.read_csv('sentiment_data.csv')
    except FileNotFoundError:
        return render_template('index.html', graph_data=None, error_message="sentiment_data.csv not found. Please run quickstart.py first.")

    # Convert timestamp to a datetime object
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    # Get the graph data as a base64 encoded string
    graph_data = create_emotion_graph(df)
    
    # Prepare the latest emotions for display
    latest_emotions = df.sort_values(by='timestamp', ascending=False).head(5)
    
    # Check for burnout signals (e.g., a high number of negative emotions in a short period)
    burnout_signal = False
    # A simple rule: if there are more than 3 instances of sadness in the last 24 hours
    now = datetime.now()
    one_day_ago = now - pd.Timedelta(days=1)
    # Check if 'sadness' is in the emotion labels before trying to filter
    if 'sadness' in df['emotion_label'].unique():
        recent_negative = df[(df['timestamp'] > one_day_ago) & (df['emotion_label'] == 'sadness')]
        if len(recent_negative) > 3:
            burnout_signal = True
            
    return render_template('index.html', 
                           graph_data=graph_data, 
                           latest_emotions=latest_emotions.to_dict('records'),
                           burnout_signal=burnout_signal)

if __name__ == '__main__':
    app.run(debug=True)
