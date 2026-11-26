"""Canal `size`: faixa de area configuravel (size_min / size_max).

Roda com: C:/Users/nicko/miniconda3/envs/napari-edit/python.exe test_size_range.py

O que esta sendo checado:
  1. Projeto salvo ANTES desta mudanca (params sem size_min/size_max) abre e
     desenha exatamente como antes -- a faixa padrao do seaborn, (18, 72).
  2. Alargar a faixa aumenta mesmo o contraste entre os pontos.
  3. size_min > size_max nao inverte o mapeamento (valor grande virando ponto
     pequeno seria uma figura mentirosa, nao um erro visivel).
  4. O script exportado pelo codegen produz as MESMAS areas que o app.
"""
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from core import codegen
from core.plot_registry import REGISTRY, _size_range

DF = pd.DataFrame({"x": np.arange(10.), "y": np.arange(10.) ** 1.2,
                   "w": np.arange(1., 11.), "g": ["a"] * 5 + ["b"] * 5})
MAP = {"x": "x", "y": "y", "size": "w"}
OLD_PARAMS = dict(alpha=0.8, palette="colorblind")      # projeto da versao anterior


def _areas(spec_key, mapping, params, df=DF):
    fig, ax = plt.subplots()
    REGISTRY[spec_key].render(ax, df, mapping, params)
    s = np.concatenate([c.get_sizes() for c in ax.collections if len(c.get_sizes()) > 1])
    plt.close(fig)
    return round(float(s.min())), round(float(s.max()))


def _areas_from_code(code, df=DF):
    fig, ax = plt.subplots()
    g = {"df": df, "pd": pd, "np": np, "plt": plt, "sns": sns, "ax": ax}
    exec(code, g)
    s = np.concatenate([c.get_sizes() for c in ax.collections if len(c.get_sizes()) > 1])
    plt.close(fig)
    return round(float(s.min())), round(float(s.max()))


def main():
    # 1. retrocompatibilidade: sem as chaves novas, nada muda
    assert _areas("scatter", MAP, OLD_PARAMS) == (18, 72)
    assert _size_range({}) == (18.0, 72.0)
    assert _size_range({"size_min": None, "size_max": None}) == (18.0, 72.0)

    # 2. alargar a faixa aumenta o contraste (razao de area 4x -> 40x)
    wide = {**OLD_PARAMS, "size_min": 10, "size_max": 400}
    assert _areas("scatter", MAP, wide) == (10, 400)
    assert _areas("scatter_density", {**MAP, "hue": "g"},
                  {**wide, "grid": 60, "levels": 10, "psize": 22}) == (10, 400)

    # 3. min > max nao inverte
    assert _size_range({"size_min": 300, "size_max": 20}) == (20.0, 300.0)

    # 4. codigo exportado = app
    code = codegen._layer_code("scatter", MAP, wide)[0]
    assert "sizes=(10.0, 400.0)" in code, code
    assert _areas_from_code(code) == (10, 400)
    assert "sizes=None" in codegen._layer_code("scatter", {"x": "x", "y": "y"}, OLD_PARAMS)[0]
    assert "sizes=(10.0, 400.0)" in "\n".join(
        codegen._layer_code("scatter_density", {**MAP, "hue": "g"},
                            {**wide, "grid": 60, "levels": 10, "psize": 22}))

    print("OK  padrao 18-72 preservado; faixa larga aplicada no app e no codigo exportado")


if __name__ == "__main__":
    main()
