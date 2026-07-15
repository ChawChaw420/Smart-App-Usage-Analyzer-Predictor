import random
import pandas as pd

apps = ['Gmail', 'Calendar', 'Slack', 'YouTube', 'Facebook', 'Instagram', 'Twitter', 'Spotify']

def generate_fake_data(num_events=100):
    data = []
    for i in range(num_events):
        timestamp = pd.Timestamp('2026-03-01 08:00') + pd.Timedelta(minutes=i*15)
        app = random.choice(apps)
        data.append([timestamp, app])
    df = pd.DataFrame(data, columns=['timestamp', 'app_name'])
    return df