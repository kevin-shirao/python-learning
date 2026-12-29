import pandas as pd

df = pd.DataFrame({
    "day":       ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
    "steps":     [9200, 10500, 8800, 11000, 7600, 9400, 10200],
    "sleep_hr":  [7.5, 8.0, 6.5, 7.0, 9.0, 7.5, 8.0],
    "protocol":  ["OMAD", "2MAD", "OMAD", "OMAD", "2MAD", "OMAD", "OMAD"],
    "cold_shower": [True, True, False, True, True, True, True],

})

goal_days = df[df["steps"] >= 10000]
print("Days with 10k+ steps:")
print(goal_days[["day", "steps", "protocol"]].to_string())

print()

low_sleep = df[df["sleep_hr"] < 7.5]
print("Days with under 7.5 hours sleep:")
print(low_sleep[["day", "sleep_hr"]].to_string())


print()
omad_goal = df[(df["protocol"] == "OMAD") & (df["steps"] >= 10000)]
print("OMAD days with 10k+ steps:")
print(omad_goal[["day", "steps", "protocol"]].to_string())

print()
either = df[(df["steps"] >= 10000) | (df["sleep_hr"] >= 8.0)]
print("Days with 10k+ steps OR 8+ hrs sleep:")
print(either[["day", "steps", "sleep_hr"]].to_string())

print()
selected_days = df[df["day"].isin(["Tue", "Thu", "Sun"])]
print("Tue, Thu and Sun:")
print(selected_days[["day", "steps", "protocol"]].to_string())
print()
df["hit_goal"] = df["steps"] >= 10000
df["steps_vs_goal"] = df["steps"] - 10000
df["sleep_rating"] = df["sleep_hr"].apply(lambda x: "Good" if x >= 8 else "Low")
print(df[["day", "steps", "hit_goal", "steps_vs_goal", "sleep_rating"]].to_string())
print()
df = df.rename(columns={"sleep_hr": "sleep_hours"})
print("After rename:")
print(list(df.columns))

print()
df = df.drop(columns=["steps_vs_goal"])
print("After drop:")
print(df[["day", "steps", "sleep_hours", "hit_goal"]].to_string())
print()
ranked = df.sort_values("steps", ascending=False).reset_index(drop=True)
ranked.index = ranked.index + 1

print("Step leaderboard:")
for i, row in ranked.iterrows():
    print(f"  #{i}  {row['day']:<5} {row['steps']:,} steps")
    print()
by_sleep = df.sort_values("sleep_hours", ascending=False)
print("Most sleep first:")
print(by_sleep[["day", "sleep_hours"]].to_string())

print()
df["wake_up_score"] = df["sleep_hours"] * df["steps"] / 1000
by_score = df.sort_values("wake_up_score", ascending=False)
print("Wake up score:")
print(by_score[["day", "steps", "sleep_hours", "wake_up_score"]].to_string())