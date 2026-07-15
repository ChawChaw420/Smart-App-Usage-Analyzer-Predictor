import random
import pandas as pd

apps = ['Gmail', 'Calendar', 'Slack', 'YouTube',
        'Facebook', 'Instagram', 'Twitter', 'Spotify']

def generate_fake_data(num_events=100):
    data = []
    base_time = pd.Timestamp('2026-03-01 08:00')

    for i in range(num_events):
        timestamp = base_time + pd.Timedelta(minutes=i*30)
        app = random.choice(apps)
        duration = random.randint(5, 120)  # minutes used
        data.append([timestamp, app, duration])

    df = pd.DataFrame(data, columns=["timestamp", "app_name", "duration"])
    return df