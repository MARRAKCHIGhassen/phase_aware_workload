import yaml

with open("very_small_test.yaml", "r") as f:
    cfg = yaml.safe_load(f)

print(cfg["defaults"]["timeout"])   # 30
print(cfg["defaults"]["region"])
print(cfg["service_a"]["timeout"])  # 10
print(cfg["service_b"]["timeout"])  # 30
print(cfg["service_b"]["region"])
