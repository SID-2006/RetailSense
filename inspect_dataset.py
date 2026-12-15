
from openpyxl import load_workbook

file_path = "data/raw/online+retail+ii/online_retail_II.xlsx"

workbook = load_workbook(
    filename=file_path,
    read_only=True,
    data_only=True
)

print("Sheet names:", workbook.sheetnames)

for sheet in workbook.worksheets:
    print(f"\nSheet: {sheet.title}")
    print("Rows:", sheet.max_row)
    print("Columns:", sheet.max_column)

    for row in sheet.iter_rows(min_row=1, max_row=4, values_only=True):
        print(row)

workbook.close()
