"""
Módulo de predicción v2
- Frutas: nombre + estado (Verde / Maduro / Dañado)
- Verduras: nombre + estado (Fresco / Dañado)
"""

import json
import numpy as np
import tensorflow as tf
from pathlib import Path
from PIL import Image
import io

BASE_DIR      = Path(__file__).parent.parent
MODELS_DIR    = BASE_DIR / "models"
METADATA_PATH = MODELS_DIR / "metadata.json"
MODEL_PATH    = MODELS_DIR / "classifier.keras"
MODEL_PATH_H5 = MODELS_DIR / "classifier.h5"  # compatibilidad v1

FRUIT_CLASSES_DEFAULT = [
    "apple_green",      "apple_ripe",      "apple_damaged",
    "banana_green",     "banana_ripe",     "banana_damaged",
    "orange_green",     "orange_ripe",     "orange_damaged",
    "strawberry_green", "strawberry_ripe", "strawberry_damaged",
    "mango_green",      "mango_ripe",      "mango_damaged",
    "grape_green",      "grape_ripe",      "grape_damaged",
    "pear_green",       "pear_ripe",       "pear_damaged",
    "pineapple_green",  "pineapple_ripe",  "pineapple_damaged",
]
VEGGIE_CLASSES_DEFAULT = [
    "carrot_fresh",   "carrot_damaged",
    "broccoli_fresh", "broccoli_damaged",
    "tomato_fresh",   "tomato_damaged",
    "potato_fresh",   "potato_damaged",
    "onion_fresh",    "onion_damaged",
    "lettuce_fresh",  "lettuce_damaged",
    "pepper_fresh",   "pepper_damaged",
    "cucumber_fresh", "cucumber_damaged",
]


class FruitVeggieClassifier:

    def __init__(self):
        self.model         = None
        self.classes       = []
        self.fruit_classes = []
        self.veggie_classes= []
        self.img_size      = (224, 224)
        self._load()

    def _load(self):
        # Cargar metadatos
        if METADATA_PATH.exists():
            with open(METADATA_PATH) as f:
                meta = json.load(f)
            self.classes        = meta["classes"]
            self.fruit_classes  = meta["fruit_classes"]
            self.veggie_classes = meta["veggie_classes"]
            self.img_size       = tuple(meta["img_size"])
        else:
            self.fruit_classes  = FRUIT_CLASSES_DEFAULT
            self.veggie_classes = VEGGIE_CLASSES_DEFAULT
            self.classes        = self.fruit_classes + self.veggie_classes

        # Cargar modelo (.keras primero, luego .h5 por compatibilidad)
        path = MODEL_PATH if MODEL_PATH.exists() else (MODEL_PATH_H5 if MODEL_PATH_H5.exists() else None)
        if path:
            print(f"✅ Cargando modelo: {path.name}")
            self.model = tf.keras.models.load_model(str(path))
            print("✅ Modelo listo.")
        else:
            print("⚠️  Modo DEMO — ejecuta 'python src/train.py' para entrenar.")

    @property
    def is_demo(self):
        return self.model is None

    def preprocess(self, src):
        if isinstance(src, (str, Path)):
            img = Image.open(src).convert("RGB")
        elif isinstance(src, bytes):
            img = Image.open(io.BytesIO(src)).convert("RGB")
        elif isinstance(src, Image.Image):
            img = src.convert("RGB")
        else:
            raise ValueError(f"Tipo no soportado: {type(src)}")
        img = img.resize(self.img_size, Image.LANCZOS)
        arr = np.array(img, dtype=np.float32) / 255.0
        return np.expand_dims(arr, 0)

    def predict(self, src):
        tensor = self.preprocess(src)
        probs  = self.model.predict(tensor, verbose=0)[0] if not self.is_demo else self._demo_probs()

        top5_idx  = np.argsort(probs)[::-1][:5]
        best_idx  = int(top5_idx[0])
        best_cls  = self.classes[best_idx]
        confidence= float(probs[best_idx])
        is_fruit  = best_cls in self.fruit_classes
        category  = "fruta" if is_fruit else "verdura"

        result = {
            "category":   category,
            "class_raw":  best_cls,
            "confidence": confidence,
            "is_demo":    self.is_demo,
            "top5": [
                {
                    "class":      self.classes[i],
                    "label":      self._fmt_label(self.classes[i]),
                    "confidence": float(probs[i]),
                    "category":   "fruta" if self.classes[i] in self.fruit_classes else "verdura"
                }
                for i in top5_idx
            ]
        }

        if is_fruit:
            name_raw, state_raw = best_cls.rsplit("_", 1)
            result["fruit"] = {
                "name":      self._fruit_es(name_raw),
                "name_raw":  name_raw,
                "state":     self._fruit_state_es(state_raw),
                "state_raw": state_raw,
                "emoji":     self._fruit_emoji(name_raw),
                "state_emoji": self._state_emoji(state_raw, "fruit"),
            }
        else:
            name_raw, state_raw = best_cls.rsplit("_", 1)
            result["vegetable"] = {
                "name":      self._veggie_es(name_raw),
                "name_raw":  name_raw,
                "state":     self._veggie_state_es(state_raw),
                "state_raw": state_raw,
                "emoji":     self._veggie_emoji(name_raw),
                "state_emoji": self._state_emoji(state_raw, "veggie"),
            }

        return result

    def _demo_probs(self):
        probs   = np.random.dirichlet(np.ones(len(self.classes)) * 0.3)
        winner  = np.random.randint(0, len(self.classes))
        probs[winner] += np.random.uniform(0.4, 0.7)
        return probs / probs.sum()

    @staticmethod
    def _fmt_label(cls):
        # Siempre tiene formato "name_state"
        parts = cls.rsplit("_", 1)
        if len(parts) == 2:
            states = {
                "green": "Verde", "ripe": "Maduro", "damaged": "Dañado",
                "fresh": "Fresco"
            }
            state_label = states.get(parts[1], parts[1].capitalize())
            return f"{parts[0].capitalize()} ({state_label})"
        return cls.capitalize()

    @staticmethod
    def _fruit_es(n):
        return {"apple":"Manzana","banana":"Plátano","orange":"Naranja",
                "strawberry":"Fresa","mango":"Mango","grape":"Uva",
                "pear":"Pera","pineapple":"Piña"}.get(n, n.capitalize())

    @staticmethod
    def _veggie_es(n):
        return {"carrot":"Zanahoria","broccoli":"Brócoli","tomato":"Tomate",
                "potato":"Papa","onion":"Cebolla","lettuce":"Lechuga",
                "pepper":"Pimiento","cucumber":"Pepino"}.get(n, n.capitalize())

    @staticmethod
    def _fruit_state_es(s):
        return {"green":"Verde","ripe":"Maduro/a","damaged":"Dañado/a"}.get(s, s.capitalize())

    @staticmethod
    def _veggie_state_es(s):
        return {"fresh":"Fresco/a","damaged":"Dañado/a"}.get(s, s.capitalize())

    @staticmethod
    def _state_emoji(state, kind):
        if kind == "fruit":
            return {"green":"🟢","ripe":"🟡","damaged":"🔴"}.get(state, "⚪")
        return {"fresh":"🟢","damaged":"🔴"}.get(state, "⚪")

    @staticmethod
    def _fruit_emoji(n):
        return {"apple":"🍎","banana":"🍌","orange":"🍊","strawberry":"🍓",
                "mango":"🥭","grape":"🍇","pear":"🍐","pineapple":"🍍"}.get(n,"🍑")

    @staticmethod
    def _veggie_emoji(n):
        return {"carrot":"🥕","broccoli":"🥦","tomato":"🍅","potato":"🥔",
                "onion":"🧅","lettuce":"🥬","pepper":"🫑","cucumber":"🥒"}.get(n,"🥗")


_classifier = None

def get_classifier():
    global _classifier
    if _classifier is None:
        _classifier = FruitVeggieClassifier()
    return _classifier
