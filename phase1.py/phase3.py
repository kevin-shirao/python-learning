import pandas as pd

data = {
    "day": ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
    "steps": [9200, 10500, 8800, 11000, 7600, 9400, 10200],
    "sleep_hrs": [7.5, 6.0, 8.0, 7.0, 5.5, 9.0, 7.5],
    "protocol": ["OMAD", "2MAD", "OMAD", "OMAD", "2MAD", "OMAD", "OMAD"]
}
df = pd.DataFrame(data)

print("Average steps by protocol:")
grouped = df.groupby("protocol")["steps"].mean().round(0)
print(grouped)

print("\nTotal steps by protocol:")
totals = df.groupby("protocol")["steps"].sum()
print(totals)
df2 = pd.DataFrame({
    "name": ["James", "Sandra", "Patrick", "Grace", "Brian", "Kevin", "James", "Sandra"],
    "city": ["Nairobi", "Mombasa", "Nairobi", "Kisumu", "Nairobi", "Mombasa", "Nairobi", "Mombasa"],
    "steps": [9200, 10500, 8100, 11000, 7400, 10800, 9800, 10200],
    "sleep_hr": [7.5, 8.0, 6.5, 7.0, 9.0, 7.5, 7.0, 8.5]
})

print("\nSteps statistics by city:")
city_stats = df2.groupby("city")["steps"].agg(["mean", "max", "min", "count"]).round(0)
print(city_stats)
df3 = pd.DataFrame({
    "city": ["Nairobi", "Nairobi", "Mombasa", "Mombasa", "Nairobi", "Kisumu", "Nairobi", "Kisumu"],
    "protocol": ["OMAD", "2MAD", "OMAD", "2MAD", "OMAD", "OMAD", "2MAD", "2MAD"],
    "steps": [9200, 10500, 8100, 11000, 9400, 10200, 7400, 8800],
    "sleep_hr": [7.5, 8.0, 6.5, 7.0, 7.5, 8.0, 9.0, 7.5]
})

print("\nAverage steps by city and protocol:")
breakdown = df3.groupby(["city", "protocol"])["steps"].mean().round(0)
print(breakdown)
df4 = pd.DataFrame({
    "name": ["James", "Sandra", "Patrick", "Grace", "Brian", "Kevin", "James", "Grace", "Sandra", "James"],
    "protocol": ["OMAD", "2MAD", "OMAD", "OMAD", "2MAD", "OMAD", "OMAD", "OMAD", "2MAD", "OMAD"],
    "city": ["Nairobi", "Mombasa", "Nairobi", "Kisumu", "Nairobi", "Mombasa", "Nairobi", "Kisumu", "Mombasa", "Nairobi"]
})

print("\nProtocol distribution:")
print(df4["protocol"].value_counts())

print("\nCity distribution:")
print(df4["city"].value_counts())
df5 = pd.DataFrame({
    "name": ["James", "Sandra", "Patrick", "Grace", "Brian"],
    "steps": [9200, None, 8100, 11000, None],
    "sleep_hr": [7.5, 8.0, None, 7.0, 9.0]
})

print("\nOriginal with NaN:")
print(df5.to_string())

print("\nRows with any missing value:")
print(df5[df5.isna().any(axis=1)].to_string())

print("\nAfter filling missing values:")
df5["steps"] = df5["steps"].fillna(df5["steps"].mean())
df5["sleep_hr"] = df5["sleep_hr"].fillna(df5["sleep_hr"].median())
print(df5.to_string())
df["bench_press_kg"] = [80, 85, 82, 90, 78, 88, 84]

print("\nAverage bench press by protocol:")
bench = df.groupby("protocol")["bench_press_kg"].mean().round(1)
print(bench)
df6 = pd.DataFrame({
    "client": ["Wanjiru", "Otieno", "Kamau", "Mwangi", "Njeri", "Odhiambo", "Achieng", "Bett"],
    "item": ["gate", "grills", "frame", "gate", "grills", "tank stand", "frame", "gate"],
    "material": ["mild steel", "angle iron", "hollow tube", "mild steel", "angle iron", "mild steel", "hollow tube", "mild steel"],
    "price_kes": [28000, 14500, 9800, 32000, 12000, 18500, 11000, 29500],
    "status": ["paid", "paid", "pending", "paid", "paid", "pending", "paid", "paid"]
})

print("\nRevenue by material type:")
by_material = df6.groupby("material")["price_kes"].agg(["sum", "mean", "count"]).round(0)
by_material.columns = ["total_kes", "avg_kes", "jobs"]
print(by_material.sort_values("total_kes", ascending=False).to_string())

print("\nPaid vs pending jobs:")
print(df6["status"].value_counts())

print("\nAverage job value by status:")
print(df6.groupby("status")["price_kes"].mean().round(0))
df6["region"] = ["Nairobi", "Kiambu", "Machakos", "Nairobi", "Kiambu", "Nairobi", "Machakos", "Kiambu"]

print("\nAverage job value by region and material:")
region_material = df6.groupby(["region", "material"])["price_kes"].mean().round(0)
print(region_material)