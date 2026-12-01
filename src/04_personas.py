import random
import pandas as pd

random.seed(42)  # same personas every time you run it

PLACES = {
    "CABA": ["Palermo", "Caballito", "Flores", "Villa Lugano", "Belgrano", "Almagro", "Mataderos", "Recoleta"],
    "GBA": ["La Matanza", "Quilmes", "Lomas de Zamora", "Morón", "Tigre", "San Isidro", "Merlo", "Avellaneda"],
    "Interior": ["Córdoba", "Rosario", "Mendoza", "San Miguel de Tucumán", "Mar del Plata", "Salta", "Neuquén", "Santa Fe"],
}
INCOME = {
    "low": {
        "text": "Con lo que entra en tu casa llegás justo a fin de mes, y algunos meses no llegás.",
        "edu": ["primario completo", "secundario incompleto", "secundario completo"],
        "jobs": ["empleado/a de comercio", "operario/a de fábrica", "trabajador/a de la construcción",
                 "repartidor/a", "empleado/a de limpieza", "cajero/a de supermercado", "trabajador/a informal"],
    },
    "high": {
        "text": "En tu casa viven cómodos y pueden ahorrar algo todos los meses.",
        "edu": ["secundario completo", "universitario completo", "posgrado"],
        "jobs": ["profesional independiente", "gerente de una empresa", "empleado/a bancario/a",
                 "ingeniero/a", "médico/a", "dueño/a de un comercio", "programador/a"],
    },
}

rows, pid = [], 0
for region, places in PLACES.items():
    for inc, spec in INCOME.items():
        for _ in range(20):
            age = random.randint(18, 75)
            rows.append({
                "persona_id": f"P{pid:03d}",
                "region": region,
                "place": random.choice(places),
                "income_group": inc,
                "income_text": spec["text"],
                "age": age,
                "gender": random.choice(["varón", "mujer"]),
                "education": random.choice(spec["edu"]),
                "occupation": "jubilado/a" if age >= 66 else random.choice(spec["jobs"]),
                "household_size": random.choices([1, 2, 3, 4, 5], weights=[15, 25, 25, 20, 15])[0],
            })
            pid += 1

df = pd.DataFrame(rows)
df.to_csv("data/processed/personas.csv", index=False)
print(f"Saved data/processed/personas.csv: {len(df)} personas")
print(df.groupby(["region", "income_group"]).size().to_string())
print("\nFirst 5:")
print(df.head().drop(columns="income_text").to_string(index=False))
