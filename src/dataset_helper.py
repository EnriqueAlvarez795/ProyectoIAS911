"""
Utilidades para el dataset v2 (frutas con 3 estados, verduras con 2 estados)
"""
from pathlib import Path

BASE_DIR    = Path(__file__).parent.parent
DATASET_DIR = BASE_DIR / "dataset"


def show_instructions():
    print("""
╔══════════════════════════════════════════════════════════════════╗
║        INSTRUCCIONES PARA CARGAR TU DATASET v2                  ║
╠══════════════════════════════════════════════════════════════════╣
║                                                                  ║
║  FRUTAS  (3 estados por fruta):                                  ║
║  dataset/fruits/<fruta>/green/    ← Sin madurar                 ║
║  dataset/fruits/<fruta>/ripe/     ← Maduro/listo                ║
║  dataset/fruits/<fruta>/damaged/  ← Dañado/podrido              ║
║                                                                  ║
║  Frutas: apple, banana, orange, strawberry,                      ║
║          mango, grape, pear, pineapple                           ║
║                                                                  ║
║  VERDURAS  (2 estados por verdura):                              ║
║  dataset/vegetables/<verdura>/fresh/    ← Fresca/en buen estado ║
║  dataset/vegetables/<verdura>/damaged/  ← Dañada/podrida        ║
║                                                                  ║
║  Verduras: carrot, broccoli, tomato, potato,                     ║
║            onion, lettuce, pepper, cucumber                      ║
║                                                                  ║
║  RECOMENDACIÓN: mínimo 50 imágenes por carpeta (200+ ideal)     ║
╚══════════════════════════════════════════════════════════════════╝
""")


def count_images():
    print("\n📊 Conteo de imágenes:\n")
    total = 0

    fruits_dir = DATASET_DIR / "fruits"
    if fruits_dir.exists():
        print("🍎 FRUTAS:")
        for fruit in sorted(fruits_dir.iterdir()):
            if not fruit.is_dir(): continue
            for state in ["green", "ripe", "damaged"]:
                d = fruit / state
                if d.exists():
                    n = len(list(d.glob("*.[jJpP][pPnN][gGwW]*")))
                    s = "✅" if n >= 50 else ("⚠️ " if n > 0 else "❌")
                    print(f"  {s} {fruit.name}/{state}: {n}")
                    total += n

    veggies_dir = DATASET_DIR / "vegetables"
    if veggies_dir.exists():
        print("\n🥕 VERDURAS:")
        for veggie in sorted(veggies_dir.iterdir()):
            if not veggie.is_dir(): continue
            for state in ["fresh", "damaged"]:
                d = veggie / state
                if d.exists():
                    n = len(list(d.glob("*.[jJpP][pPnN][gGwW]*")))
                    s = "✅" if n >= 50 else ("⚠️ " if n > 0 else "❌")
                    print(f"  {s} {veggie.name}/{state}: {n}")
                    total += n

    print(f"\n  Total: {total} imágenes")
    if total == 0:
        print("  ❌ Sin imágenes. Lee las instrucciones arriba.")
    elif total < 200:
        print("  ⚠️  Pocas imágenes — el modelo puede tener baja precisión.")
    else:
        print("  ✅ Listo para entrenar.")
    return total


if __name__ == "__main__":
    show_instructions()
    count_images()
