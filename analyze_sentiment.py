import pandas as pd
import matplotlib.pyplot as plt

def analyze_and_visualize():
    try:
        df = pd.read_csv('sentiment_data.csv')
    except FileNotFoundError:
        print("Error: 'sentiment_data.csv' not found. Please run quickstart.py first to generate the data.")
        return

    df['timestamp'] = pd.to_datetime(df['timestamp'])

    # Get a count of all emotion labels
    emotion_counts = df.groupby(df['timestamp'].dt.date)['emotion_label'].value_counts().unstack(fill_value=0)

    # Check if there are any negative emotions detected
    if 'sadness' in emotion_counts.columns or 'anger' in emotion_counts.columns or 'fear' in emotion_counts.columns:
        # If there are negative emotions, create a stacked bar chart
        daily_negative_emotions = emotion_counts[['sadness', 'anger', 'fear']].sum(axis=1)

        plt.figure(figsize=(10, 6))
        daily_negative_emotions.plot(kind='bar')
        plt.title('Daily Count of Negative Emotions')
        plt.xlabel('Date')
        plt.ylabel('Number of Negative Emotions')
        plt.grid(axis='y')
        plt.show()
    else:
        # If no negative emotions are found, display a message and plot a more general overview
        print("No negative emotions detected in the collected data. Plotting general emotion counts.")
        emotion_counts.plot(kind='bar', stacked=True, figsize=(10, 6))
        plt.title('Daily Emotion Counts (General Overview)')
        plt.xlabel('Date')
        plt.ylabel('Total Count')
        plt.grid(axis='y')
        plt.show()

if __name__ == '__main__':
    analyze_and_visualize()