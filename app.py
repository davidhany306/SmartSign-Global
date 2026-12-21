import base64
import io
import json
import time
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError
from tensorflow import keras

st.set_page_config(page_title="SmartSign Global", page_icon="🚦", layout="wide")

# Match the GitHub Pages demo.
st.markdown("""
<style>
    .stApp {background: #f4f7f7; color: #14252d;}
    .block-container {max-width: 1100px; padding-top: 2.5rem;}
    [data-testid="stHeader"] {background: #f4f7f7;}
    [data-testid="stVerticalBlockBorderWrapper"] {background: white; border-radius: 16px;}
    [data-testid="stMetric"] {background: white; border: 1px solid #dbe4e6;
        padding: 15px; border-radius: 12px;}
    [data-testid="stMetricValue"] {color: #14252d; font-size: 1.65rem;}
    [data-testid="stMetricLabel"] {color: #657780;}
    .brand {display: flex; align-items: center; gap: 12px; font-size: 22px;
        font-weight: 750; margin-bottom: 1.4rem;}
    .logo {background: #176c5e; color: white; border-radius: 10px;
        display: inline-grid; place-items: center; width: 36px; height: 36px;}
    .prediction {background: #e9f3ee; border-radius: 12px; padding: 20px; margin-bottom: 16px;}
    .prediction small {color: #657780;}
    .prediction h2 {font-size: 26px; padding: 8px 0; color: #14252d;}
    .score {font-size: 34px; color: #176c5e; font-weight: 750;}
    .track {height: 8px; border-radius: 8px; background: #d4e3db; margin: 12px 0;}
    .fill {height: 8px; border-radius: 8px; background: #176c5e;}
    .preview {background: #f0f4f4; border-radius: 12px; height: 240px;
        display: flex; align-items: center; justify-content: center; overflow: hidden;}
    .preview img {max-width: 95%; max-height: 210px; object-fit: contain;}
    .prob {display: flex; justify-content: space-between; padding: 5px 0;
        gap: 10px; color: #14252d; font-size: 14px;}
    .stButton button {border-radius: 9px; border-color: #dbe4e6;}
    .stButton button[kind="primary"] {background: #176c5e; color: white; border: 0;}
    .stCaption {color: #657780;}
</style>
<div class="brand"><span class="logo">S</span>SmartSign Global</div>
""", unsafe_allow_html=True)

st.title("Traffic sign recognition")
st.caption("Upload a cropped traffic sign or select an illustrated example. "
           "The trained CNN predicts one of 44 common international sign categories.")

root = Path(__file__).resolve().parent
if not (root / "best_model.keras").exists() or not (root / "class_names.json").exists():
    st.info("Place best_model.keras and class_names.json beside app.py.")
    st.stop()


@st.cache_resource
def load_model():
    return keras.models.load_model(root / "best_model.keras", compile=False)


model = load_model()
names = json.loads((root / "class_names.json").read_text())
if model.output_shape[-1] != len(names):
    st.error("Model and class names do not match.")
    st.stop()

# These metrics belong to the included pretrained demonstration model.
metrics_file = root / "demo_metrics.json"
if metrics_file.exists():
    metrics = json.loads(metrics_file.read_text())
    columns = st.columns(4)
    columns[0].metric("Sign classes", len(names))
    columns[1].metric("Training images", f"{metrics['training_images']:,}")
    columns[2].metric("Training epochs", metrics["epochs"])
    columns[3].metric("Held-out test accuracy", f"{metrics['test_accuracy']:.1%}")


def decode_example(example):
    return Image.open(io.BytesIO(base64.b64decode(example["image"].split(",", 1)[1]))).convert("RGB")


def predict(image):
    _, h, w, _ = model.input_shape
    pixels = np.array(image.resize((w, h)), dtype=np.uint8)[None, ...]
    start = time.perf_counter()
    scores = model.predict(pixels, verbose=0)[0]
    elapsed = round((time.perf_counter() - start) * 1000)
    top3 = np.argsort(scores)[-3:][::-1]
    return scores, top3, elapsed


def show_preview(image):
    thumbnail = image.copy()
    thumbnail.thumbnail((520, 420))
    buffer = io.BytesIO()
    thumbnail.save(buffer, format="PNG")
    data = base64.b64encode(buffer.getvalue()).decode()
    st.markdown(f'<div class="preview"><img alt="Selected traffic sign" '
                f'src="data:image/png;base64,{data}"></div>', unsafe_allow_html=True)


# Embedded illustrations from the GitHub Pages demo (no extra asset file needed).
examples = [
  {
    "image": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAIAAAACACAIAAABMXPacAAAJEklEQVR4nO2deXAT1x3Hn05bdWRZlmUEAhkCxhQUMMe0JiYlEE/KmED/cBqcqckfMBPTNlM6TtImNGTaNEyPaQimmQKTyUxS6DSMOyXHDEcHYw5nIKl8BERtx3F9gLCoJNvSSliWJW3/2IxYryUhad/uT8f7/MU+P+3v6ftBe7xdrSRfDQ0jAhxS6AHkOkQAMEQAMEQAMEQAMEQAMEQAMEQAMEQAMEQAMEQAMEQAMHLY8uVlJtgBIIT6h0cAq0N+AtIhfQQ9DDABaZI+A+BgYASkVfoMUEMC2Adw3uqlpeXijyHCxq/6I/8uLzOJvz8Q+xOQVunPHoD4nwNRBaRb+gywDsQTkJ7pMwA6EElAOqfPAOVADAHpnz4DiAPBBWRK+gziOxBWQGalzyCyAwEFZGL6DGI6EEpA5qbPIJoDQQRkevoM4jjALyA70mcQwQFmAdmUPoPQDnAKyL70GQR1gE1AtqbPIJwDPAKyO30GgRxgEJAL6TMI4YCvgNxJnwG7A14Cci19BrwOUheQm+kzYHSQooBcTp8Bl4NUBJD0GbA4SFoASZ8NfwfJCSDpz4angyQEkPRjwcdBogJI+vFJ2UEqO2GSflRSi4V8PwAYIgAYIgAYIgAYIgAYIgAYIgAYIgAYIgAYIgAY3F/Sk0iKH3tMX7tVbTbnGQyyggI6GAxS1JTd7h8Z9vb0er7s9nR1haemmO7fOd+qMiU9hRuanGxftZLbKpXqHn9cW11duHpN3pw5co2GDoWC4+P+O3fcln+72to8XV2xVmhs2Lnk9dej/okOhUJe79RdO3XD6jh7duzKZRQOJzvgOOAUkGcwfPvQIc2atexGiUymzMtTlpSozWZ97VaEkKezs6t+B8a6CCH9li2LXnxJVVbGaZepVHnz5mnWrTPt+bG7wzJw4ABltSa1ZolMJtdo5BpNwdIKQ10dZbX2vvzSvYEBXCPHtgmSqVSrjp/gpB+jqwxXUYQQkkiW7N+//PCfZ6fPQbN2XeWHJw1PP82nmtpsrjzxt/wFC/ishA02AfN37XpgBEKwqKnJuPO5BDtLlcqKNw+U1NTwqajQ6Za8tp/PGthg2wSVPPl99uLYpYu33n3X198fpChFUVHBsmXa9Y+Wbt+eN2cOu9sXNU9w1qPQah/9/At2S8cPtnt7eqIW1axdZ2rcw26hg0Hb8eN3T/3z3tCQRC5/qGKZcWcDs+n7Bqm04g9/nNi8Keh2x3ovvv5+y9ZahBCSSJQ6nba6evErryp0ukgH3caNCp1u2uWKtYbEwSZAxfpUTk9MWPfsoUMhZjHgdAba28fb2//71p/0W7YUf28jrqIL9+6dsRwO3/zpT1xtbZEGd4fF3WEx9fYtamqKNMrV6gW7dw8ePPjgAjQdcDrvfvxx0Os1Hzl6v10qVa9YMXb5Mu93gPEwVCKJ/DPk80XSn0E47Dh9uu+VX2IpqNTri6qq2C13Tp5kpx9h5NhRT3c3u6V02/akalHXr3Na5BpNUmuIBTYBvv77D13INxorfvd7oXcJRevXc1pGP/x79K40zflTvtGY1I5UvZJ71BtnC5YU2DZB9paWwsrKyKKhrs5QV+e32Xx9ffcGBijrDbfFEnA4cJVDCHEEhycnvX19sTpzPgEIIZXJ5L9164FVFDqdtrp6yav7ZrSGw9TNm4kPNQ7YBIz+o6Woqqp02zZ2Y77RmG806jZvRgghmvZ0d9/+4H3H6dNYKiqKitiLgbGxOKdIAaeT+3KtNlbngvJy9lNUZuO6dAnLHhjh3AfQdM+LTX2/2ue/fTt6B4mkcPXq5YeaV/zliEShwFCRtdfB3Dku0y7X12/+FtfaMM8F2VtaPn9ic3d9/dDhZtfFi1N2++w+JTU1C194gX+t6fFx9qKiuBhJY74dJesgMurLE4SyWrsbfpTItitBBHhgE027OzvcnR3MklKv11ZvMDU2fmvx4kgXww+fGXz7bZ51Jodn/PaHTKV6aOlSb29v1M7s/dM3Lx9J6NlMdCgU8vmm7KOU9abz7JmxK1eiH+CliuBPzAo4HHc/OjVx7WrV5SuRRmVJiVyj4XkgMXH1Kqdl7o76/t/8Omrnuc/MmH3y22xx/hffPxETHmyboOWHmufuqJeqVFH/Gp6eRjQ9s4nvnGLA4Zi4do3dMu/ZZ6Oe5S14/vnCNWvYLf/79BOe1XGB70z44Yf1tbWL9+0ba7sw9tln1PUbU/bRkNcrLyxUP7Jy4c/3sneDQY8nSFH8iw4dbq5kn4tJpeajR21//cB+6qPJoUFmKmJeQ0PpU0+xXxXyem+99x7/6ljAvAmSqVT62q0z5l6i4brQiqWc22IZOXbM1NgYaZHI5fN37Z6/a3fM14TDvb94GddpFH8ArogFKWqouRnX2gYPvmU7cTzBzuFAoG//a87z53FV5w82Ac5/nZt9sjObe4ODXz6302+z4aqLaPrrN974z96fPfCoxtPZ2V1fb29pwVYaB9g2QcPvvDNy5Ih61aqi71apHzGryhbmlZbKCgoQQiGfzz866uvtcbW2Oltb6WAQV9EIjjNnHOfO6TZtKt6wobBytbK0VK7RoFBo2u322267LR2uC61xLkkCIknwl/TYN7yT29NjwZ7ASPAZsOSuCGCIAGCIAGCIAGCIAGCIAGCIAGCIAGCIAGCIAGBSERD/joGcJbVYEhXAmdkgDjhwAkn8x4CS+AQQB7FIOX2U7CaIOJgNn/RRCvsA4oANz/RRajth4oCBf/oo5cNQ4gBL+ojPeUAuO8CVPuJ5IpabDjCmj/ifCeeaA7zpIyxTEbnjAHv6CNdcUC44ECJ9hHEyLrsdCJQ+wjsbmq0OhEsfYZ+Ozj4HgqaPhLgekE0OhE4fCXRBJjsciJA+Eu6KWKY7ECd9JOglycx1IFr6SOhrwpnoQMz0kQgX5TPLgcjpI3HuisgUB+Knj0S7LSX9HYCkj8S8LyidHUClj0S+MSs9HQCmj8S/My7dHMCmjxL/kh5eBPp9dp6Inz6CujcU5K3GB2pIYDfnppUDwMFA3h2dJg5ghyH484LikyYOACHfDwCGCACGCACGCACGCACGCACGCACGCACGCACGCACGCACGCADm/8Vosj0T3d1wAAAAAElFTkSuQmCC",
    "label": 36
  },
  {
    "image": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAIAAAACACAIAAABMXPacAAAD1ElEQVR4nO2dS3LdMAwE5VTOkayca+TsuYa9iXOSLFD1iqUPBZAAhiKn1/azOC2ANmmJbx9/vzaC4xv6AlaHAsBQABgKAEMBYCgADAWAoQAwFADmO/oCDLz//KH/4s+vf3FX4sjQAkyJ1793WB/DCegJXfmxQ8kYRUBQ7vWfNYIJvAB99H9+ves/9vfHp/JHYzW8AZejb6M3JV7n1gdKA0ZAPXrH3I/UTeRryBZQiT409yMVE5ka8gSME30JXEOSgNP0gbkfOTWR4CBjKWL89LeL60n45Ti2Ah4R/Y7kUggUcEx/8OhLjhqCHES1oEenv51dbVA7ChHw9PSFHAf+LWh3lU+MfseuHfn2IucKmC/97TAK3zrwFDBl+kKcAzcBE6cvBDnwETB9+kKEAwcBi6QvuDvoFbBU+oKvA89JeIX0BceRdgnI3MgdmZ4c2gUs2HxKvBpRo4DF0xdcHDjMAWumL/SPvUUAW/8VDcn0VsDKt7/QmYBZAG//OtZ8uiqAt7/Qk4NNQKmX6ZeUaZiKgA9ogDEIYPfXo8+qsQLYf460ZaIVwNvfijKxlgrg7X9FQzKchMGoBLD/tKHJzVwB7D91rPmwBYGhADD3Arj8YMW0LMEKAEMBYAIf1NY8Kv0ggtpvVAVMlv4WNqIbAW0z8HzpC/px6edhzgFgKAAMBYChADAUAIYCwFAAGAoAQwFgKAAMBYChADAUAIYCwNwIKF/N0rYYOxNtC/L119tEVcB8DoJGFLglOZ+DCDgHgKEAMPcC2ubhldHPwBsrAA4FgDELYBeqY81HJWCEs1aeiCY3tiAwLQLYha5oSEYrgF3IijKxxhbEIjjSlolBAItAjz4rTsJgbAK4LHGFafmhpKsC6EDoycEsgDNBHWs+vXMAi6AzgRYBLIIrGpJx+C1o5SLoH3ujgJ3qNR24HO7TXgGLO/A6WqmrBXEyEHpy8PxLeJ0icBxpr4AFG5HvuW4OFbCUA/dT9Xxa0CIOIs40dJsDpncQdKKk5yQ8sYO48zyd9wOmdBB6mmrIidpznCe8pZyrHbIjdrzKJ5ZCzqnmUVuST3eQdqZ8SAt6cfqyqMHb0emNErfoEitAeIqG5OiFjP+KOB3DaB0Jkv6WUwFC5d11wGqo3Ac5a715AoRxNMCjF7IFCPU3OYaaqLe+/B0OjADh9sXWjiZupxzU5hJSgKA/nsPkQz/JY/f18AIEyCkpI2ypBj4pb+KVRYKJEXJ/MYqAF2U6jjKGCr1kOAElu9RMPoZNfMfQAnY8JVMTfEADDAWAoQAwFACGAsBQABgKAEMBYP4DKOfABgbjm7wAAAAASUVORK5CYII=",
    "label": 15
  },
  {
    "image": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAIAAAACACAIAAABMXPacAAAD4ElEQVR4nO2dUW4bMRBDmaLnaL/Sa/TsvUby0+Qk/VjAGMB1LK2kIakdfgVJYEjzyNFk7d28vP39QImnb+wFXF0FgKwCQFYBIKsAkFUAyCoAZBUAsgoAWQWArAJAVgEgqwCQVQDIKgBkFQCyCgBZBYCsAkDW90c/eP35I3MdV9D7x+f9Nx8m4L+/XTqtR/WsFkTWwxYE4P3j89aI/vx6TVnPVvr99n588UU7aU3A7bVKjWqs2BMAdRKM6+sadpwBFYJ2tdfqOYAIsBi0KFbpaQtpSkA1onNqqVv3GFoh+Fq99WkFUCHoVWPFzvwhViF4pBOV6QBQIWhXe61OXoqoENzrXE1eeu+QiVdJn16f2IZT1067WkV3ArpefY8rSF276G3UQ1dDtzH4oEbqcAbApUKw1P4Yfz+gQjBYgZMALhKC1fbHlHfErhyC8b2fB9B1ldQxBOtGz6ihBGzciBKaz6Fpb8pfrRHN2u8ogC1DkGZ/zP1YynVCMHGnEwBsFoJM+2P6B7OuEIK5e5wDYJuRNGf0jJqWgA0aUXLzObTks6G7NqIV+5oJwDoEFPtj3aej9wvBoh1NBmAaApb9sfT+gJ1CsG4v8wHYjaT5o2fUkgQYNSJi8zm0/BYl90a0ev2rAFiEgG5/5Nyk5xuChJUvBCAeAgX7I+02VccQ5Kx5LQDZkZQ7ekYtT4BgIxJpPodS75R3aUSZ68wAIBUCKfsj/1kR+iFIXmESAJEQqNkflKelKIcgf215AOgjqc7oGZWaAJf7LDPXSXtgU3IIZO8nzAZAOY0Fz96bmI8s0zmNiSshAEgOgbL9QX9on0IIuGvgAEgbSTVHzyhaAtRGUtZ6JJ4buigEsqNnFBPA0tNY/Oy9SSIBYJhRwf6gA1gUAhf7gw4gKtOSIvaHAoDpI6n+6BnFBwBeFejVhwiAqMEQWIyeUSoAppzGRmfvTSoAotaZVM3+kAIwGAJH+0MKQNQKqwraH2oATo+kXqNnlBYArK+OVPUhCCCqMQR2o2eUIoB1V0nV7A9NAFHj5lW2P2QBrLCqoP0hCyBqxMLi9ocygPH/3iQ7ekbpAsC8qslWH+IAonpDoN98DqkDGDevsv2hDyCq3dQu9ocFgBELi9sfFgCiWqxtZH+4AGgfSS1GzygPAOivpkX1YQQg6lEIvJrPIScA7aZ2sT+8AETdm93R/rAD0GJtI/vDDkBUtLyp/eEI4H4ktRs9o/wA4HGV7aoPUwBRvs3nkCuAe7M72h++ALaRMYBoeVP7wxrAHvIGcBjf1/5wBwDz6mMDAO4qAGQVALIKAFkFgKwCQFYBIKsAkPUPm3NDo2ufliwAAAAASUVORK5CYII=",
    "label": 43
  },
  {
    "image": "data:image/png;base64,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",
    "label": 35
  },
  {
    "image": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAIAAAACACAIAAABMXPacAAAEbklEQVR4nO3cXWhTZxzH8efkpanVuabtzJC20W2xLaKCyuiE1RfmhfRi7GasbsguBnNe1Cu9mDimDLzwQiaiDlYYvZgy2HohVQdjL6idQ4ey4luKto0a2sY2KYtNk5Oc40Vkvkya59Qcf8lzfp+rUp6Ef58vyTk5OVQLDw0LwnGhB3A6BgBjADAGAGMAMAYAYwAwBgBjADAGAGMAMI/VB4SCjXbMoZKB4Yj8YmuvAO6+DEu7ZCEAd1+e/F7JBuDuWyW5Y1LHgKeeK9DRO5uJnGH0WPt/P4eCjQWPB5bPgrj7M7O6PzwNBWMAMAYAYwAwBgBjADAGAGMAMAYAYwAwBgBjADAGAGMAMAYAYwAwBgBjADAGALN8Y5ZNer5oXdNSO+uHm6bIZI20bsSTmdhkenh0KhxNXr45eXEgnkxlizhn0ZVKgOekacLndfm8rvlVnuCCqtUhf/732ZzZd3W8py/6U190OpPDDvlMir8Fedxa27K6A58uv3RoQ+e7r1d4S+7vLbmBbFLzUsWuD5rP7F+78o1q9CxPcEqAvEWBqhNfrnm/rR49yCPOCiCE8Li1g1tXdKxrQA/ykOMCCCE0Tez/ZNmbTX70IEI4M4AQwuvWvt66wlcCx2T8BCivvTp3yztB9BTl9jmgccuptG489Uuvx1U919tUP+/tpXWb1zcsqPZJPtu29sXfnh40zWJPaYUKrwA9a8Qm02evjO/74cbqzl+7fh6SfODC2jlvNc/+43dRqBDgcWnd+Py7K9+cHJRcv255na3zFKRagLyvjl+/cy8ls3JVCHwupGaAjG4c/+OOzMrFgSq7h5mZmgGEEOevT8gsC/gr7Z5kZsoGGE1MyyzzuDWvB7kJygbQhCa7FHoeqmyAgF/q04CeM/UcA9igtalGZtlYXOqdyj5qBvB5XR3rpa533hq5b/cwM1MzwO7NLQtrpE5v/h5I2DxLAWV2Laigygr3no9aPt4oe5Xt9/6YrfMUpEKA/MW4JfXz2pbWfbih4ZWXZS/GRcdTkh8X7FNmASLdm4r4bId7wZdCharHABmDI/e7f8H/43KHBsjmzO1H//n/VwsvnkMD7Ozq/+sG+N0/r8yOAc8vmzN3dPV//9tt9CAPOSvA7Vjqs0OXLoTj6EEecUqARFI/evLWkd7BUrtDVPEAOcP889pET1/0x3N3U+nS2vo8dQLoWWNaNxJJfSyRjsSmwneTl28mLoTj//L29CJ65m0pZc2hp6GlgwHAGACMAcAYAIwBwBgAjAHAGACMAcAYAIwBwBgAjAHAGACMAcAYAKxUvhF7b+959AgYfAWAMQAYA4AxABgDgDEAGAOAMQAYA4AxABgDgDEAGAOAMQAYA4AxABgDgDEAGAOAMQAYA4AxABgDgDEAmOUAo8fa7ZhDGVb3RwsPSf3ftFCwcVbzONrAcKTgGtlXgMxz0eMkd8zCWxAbyJPfK2vHADaQYWmXLN8dzQbFxdNQMAYAYwAwBgBjADAGAGMAMAYAYwAwBgB7AJwLEzW3DgebAAAAAElFTkSuQmCC",
    "label": 24
  },
  {
    "image": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAIAAAACACAIAAABMXPacAAAEHUlEQVR4nO2dzXHcMAyF5Yx7yC05pRpXkApTQZpJLnFu6SIHenY0opYCSAAPFN939f5Q7xPAXcorvvz6874RHJ/QA1gdCgBDAWAoAAwFgKEAMBQAhgLAUACYV/QAFHz7+kX+4N/vf/1GYkhqAarE289N6yOdgJHQhS+bSkYWAU65t98rgwm8AHn0n7//lL/svx9vwrfGangBLkdfRq9KvM2lD5QGjIB29Ia517RNxGuIFtCI3jX3moaJSA1xAvJEvweuIUjAafrA3GtOTQQ4iFiKyJ/+9mQ8AR+OfStgiugPBJeCo4A6/eTR76k1ODnwakFTp7+djdapHbkImD39QowD+xZ0GOWM0R84tCPbXmRcAfdLf6uOwrYOLAXcMv2CnwMzAaj0JaueJjg5sBGATX9qBwYCMpz78zoYFXDjvv8MWweWk3Bk+vUpH1YEm+mRDgmIvJC751nWkQ72jOTQLyBD69f+1RCrRtQpYMHWX2PiwGAOwLb+vsdYMX7sPQKytf6RR9rSkcxoBSRp/eOP72YwAbUAyOnflyakDrT5DFXAmnNvzUgOOgF7vWmbj9VzVezTUBVB9h9ojCeImpCFKATEd3+r7OIdyLPqrICA/mObWoCDvkykAlCf/edFmFhPBUx3+vu95oGOZDJOwn5JJZyQRQIi+493RpEOJLmpK4Bfvtpo88nVgmJOz1SNKJGAyFzyOLgWELP8EJ+I3zuqliVSVADqfMxQBykErAxeAPY0hBcBWAD8+OFjuPh9AOQCQE13RknG3PhJAb4FLQ4FgKEAMBQAhgLAUAAYCgBDAWAoAAwFgKEAMBQAhgLAUACYCwH7ddQMa/ezIFyL3lgBcCgADAWAoQAw1wI4D2uRz8AbKwAOBYBRC2AXaqPNRyQgw14rMyLJjS0ITI8AdqFndCQjFcAupEWYWGcLYhHU9GWiEMAikCPPipMwGJ0ALks8Q7X8sGeoAuigMJKDWgBngjbafEbnABbBYAI9AlgEz+hIxuBT0MpFMH7snQIOqtd0YLK5T38FLO7AamuloRbEyaAwkoPlN+F1isDwSEcFLNiIbPd1s9lJb53tBMx31bNpQYvUgceehmZzwO0dOO0oaTkJ39iB336extcDbunAdTdVlx2177Gf8Bayr7bLFbF6lDOWQsyu5l6XJGd3ELanvEsLenB608bk7ej0RPFbdPEVUJhFQ3D0hYj/ijg9hmwdCZL+FlMBhcY9ZJPcWu9AzFpvnIBCHg3w6AvRAgrtOyq7mmi3vvgrHBgBhcsbWxuauJxyUBeXkAIK8u05VD7kkzz2uh5eQAGyS1OGS6qv6AF88MgiwESG3B9kEfBgn46hjFSh70knYM8hNZWPtIkfSC3gwCyZquAPNMBQABgKAEMBYCgADAWAoQAwFADmPxtuC7iKDfQVAAAAAElFTkSuQmCC",
    "label": 6
  }
]

if "selected_example" not in st.session_state:
    st.session_state.selected_example = 0 if examples else None
    st.session_state.upload_version = 0


def choose_example(index):
    st.session_state.selected_example = index
    st.session_state.upload_version += 1


left, right = st.columns(2, gap="medium")
image = None
actual = None

with left:
    with st.container(border=True):
        st.subheader("Input image")
        preview = st.empty()
        upload = st.file_uploader(
            "Upload image", type=["jpg", "jpeg", "png", "webp"],
            key=f"upload_{st.session_state.upload_version}"
        )
        if upload is not None:
            try:
                image = ImageOps.exif_transpose(Image.open(upload)).convert("RGB")
            except (UnidentifiedImageError, OSError):
                st.error("Unable to read this image. Choose a different file.")
            if image is not None:
                width, height = image.size
                with st.expander("Crop uploaded photo to isolate the sign"):
                    st.caption("Adjust the edges until only the sign remains.")
                    l, r = st.slider("Horizontal crop (%)", 0, 100, (0, 100), key=f"horizontal_{upload.file_id}")
                    t, b = st.slider("Vertical crop (%)", 0, 100, (0, 100), key=f"vertical_{upload.file_id}")
                    box = (int(width*l/100), int(height*t/100),
                           int(width*r/100), int(height*b/100))
                    if box[2] > box[0] and box[3] > box[1]:
                        image = image.crop(box)
                    else:
                        st.warning("Choose a crop with positive width and height.")
                        image = None
        elif st.session_state.selected_example is not None:
            example = examples[st.session_state.selected_example]
            image = decode_example(example)
            actual = names[str(example["label"])]

        with preview.container():
            if image is not None:
                show_preview(image)
            else:
                st.info("Upload an image to get started.")
        st.caption(f"Example label: {actual}" if actual else "PNG, JPG, or WEBP")

with right:
    with st.container(border=True):
        st.subheader("Model prediction")
        if image is not None:
            scores, top3, elapsed = predict(image)
            label = names[str(top3[0])]
            confidence = float(scores[top3[0]])
            st.markdown(f"""
            <div class="prediction">
              <small>Predicted class</small>
              <h2>{label}</h2>
              <div class="score">{confidence:.1%}</div>
              <div class="track"><div class="fill" style="width:{confidence*100:.3f}%"></div></div>
              <small>Model score (not calibrated)</small>
            </div>
            """, unsafe_allow_html=True)
            if confidence < 0.65:
                st.warning("Low score: try a clearer, closer crop.")
            st.markdown("**Top three predictions**")
            for i in top3:
                st.markdown(f'<div class="prob"><span>{names[str(i)]}</span>'
                            f'<strong>{scores[i]:.1%}</strong></div>', unsafe_allow_html=True)
            st.caption(f"Inference completed in {elapsed} ms · {len(scores)} probabilities")
            if actual:
                if label == actual:
                    st.success("Example prediction is correct.")
                else:
                    st.warning(f"Example label: {actual}. Prediction differs.")
        else:
            st.info("Waiting for an image.")

if examples:
    with st.container(border=True):
        st.subheader("Try illustrative sign examples")
        for i, column in enumerate(st.columns(len(examples))):
            with column:
                sample = examples[i]
                st.image(decode_example(sample), width=76)
                st.button(names[str(sample["label"])], key=f"example_{i}",
                          on_click=choose_example, args=(i,), use_container_width=True)

st.caption("Educational demonstration. The model recognizes cropped signs from 44 common categories. "
           "Exact speed-limit values are not read; predictions can be wrong even at high scores. "
           "Do not use for driving or navigation.")
