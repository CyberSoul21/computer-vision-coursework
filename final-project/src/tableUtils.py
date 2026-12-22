"""CSV output shared by the numbered experiments."""
import csv


def saveTable(rows, fileName):
    if not rows:
        raise ValueError(f'No rows for {fileName}')
    with fileName.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
