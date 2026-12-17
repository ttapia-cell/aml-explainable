"""Calcula las variables por cuenta en un proceso aparte y las guarda en disco.

Uso desde la terminal (en la carpeta del repositorio):
    python -m src.build_features

Correrlo fuera del cuaderno evita que el cálculo compita por memoria con el
dataset que el cuaderno ya tiene cargado. Al terminar, el proceso libera toda
su memoria.
"""
import resource
import time

from src.data import PARQUET, load
from src.features import FEATURES, build_from_parquet, features_up_to_date


def main() -> None:
    if not PARQUET.exists():
        print("Creando el Parquet a partir del CSV (solo la primera vez)...")
        load()
    if features_up_to_date(PARQUET, FEATURES):
        print(f"{FEATURES.name} ya corresponde al dataset y al código actuales; no se recalcula.")
        return
    t0 = time.time()
    build_from_parquet(PARQUET, FEATURES)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024
    print(f"Variables guardadas en {FEATURES} en {time.time() - t0:.0f} s "
          f"(memoria máxima: {peak:.1f} GB). Manifiesto: features.manifest.json")


if __name__ == "__main__":
    main()
