import pandas as pd

print("Downloading original dataset to build a heavy test file...")
url = "https://raw.githubusercontent.com/andhikaw789/Customer-Personality-Analysis/main/marketing_campaign.csv"
df = pd.read_csv(url, sep='\t')

# Take the first 100 rows to make it 'heavy' enough for 3D plotting and clustering
df_test = df.head(100).copy()

# Modify the income of the first 25 rows to a ridiculously high number 
# so you can instantly recognize it in the Streamlit Dashboard's KPI metrics!
df_test.loc[:25, 'Income'] = 950000

# Save to CSV
df_test.to_csv("test_dataset.csv", index=False)
print("✅ Successfully generated 'test_dataset.csv' with 100 rows!")
print("You can now upload this file in the Streamlit app without encountering any 3D rendering errors.")
