import csv
from pathlib import Path
import requests

rows = [
    ['age', 'income', 'score', 'label'],
    [25, 50000, 1.2, 0],
    [30, 60000, 2.3, 1],
    [35, 70000, 3.4, 1],
    [40, 80000, 4.5, 1],
    [45, 90000, 5.6, 0],
    [50, 100000, 6.7, 1],
]
path = Path('sample.csv')
with path.open('w', newline='', encoding='utf-8') as fh:
    writer = csv.writer(fh)
    writer.writerows(rows)

with path.open('rb') as fh:
    response = requests.post(
        'http://localhost:8000/jobs',
        files={'file': ('sample.csv', fh, 'text/csv')},
        data={'target_column': 'label', 'task_type': 'classification', 'time_budget_seconds': '30'},
        timeout=60,
    )
print(response.status_code)
print(response.text)
