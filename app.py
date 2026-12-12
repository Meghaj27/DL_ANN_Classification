from pathlib import Path
import io
import json
import math
import pickletools
import zipfile

import h5py
import numpy as np
from flask import Flask, render_template_string, request

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 32 * 1024

MODEL_PATH = Path(__file__).resolve().with_name('annclassification.pkl')

FEATURE_NAMES = [f'Feature {i}' for i in range(1, 12)]
CLASS_NAMES = {0: 'Category 0', 1: 'Category 1'}
THRESHOLD = 0.5


# ==========================================
# LOAD TRAINED ANN MODEL
# ==========================================

def load_weights(path):
    with path.open('rb') as f:
        archive = next(
            (
                arg for _, arg, _ in pickletools.genops(f)
                if isinstance(arg, bytes)
                and arg.startswith(b'PK\x03\x04')
            ),
            None
        )

    if archive is None:
        raise ValueError('Invalid Keras model archive.')

    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        config = json.loads(z.read('config.json'))
        layers = config['config']['layers']

        if (
            config['class_name'] != 'Sequential'
            or layers[0]['config']['batch_shape'][-1] != 11
            or [
                (
                    l['class_name'],
                    l['config'].get('units'),
                    l['config'].get('activation')
                )
                for l in layers[1:]
            ] != [
                ('Dense', 8, 'relu'),
                ('Dense', 7, 'relu'),
                ('Dense', 1, 'sigmoid')
            ]
        ):
            raise ValueError('Unexpected ANN architecture.')

        with h5py.File(
            io.BytesIO(z.read('model.weights.h5')), 'r'
        ) as h:

            weights = tuple(
                (
                    np.asarray(
                        h[f'layers/{name}/vars/0'],
                        dtype=np.float32
                    ),
                    np.asarray(
                        h[f'layers/{name}/vars/1'],
                        dtype=np.float32
                    )
                )
                for name in ('dense', 'dense_1', 'dense_2')
            )

    for (w, b), shape in zip(
        weights, ((11, 8), (8, 7), (7, 1))
    ):
        if (
            w.shape != shape
            or b.shape != (shape[1],)
            or not np.isfinite(w).all()
            or not np.isfinite(b).all()
        ):
            raise ValueError('Invalid model weights.')

    return weights


WEIGHTS = load_weights(MODEL_PATH)


# ==========================================
# ANN CLASSIFICATION
# ==========================================

def predict(values):
    x = np.asarray(values, dtype=np.float32).reshape(1, 11)

    if not np.isfinite(x).all():
        raise ValueError('Invalid numerical values.')

    with np.errstate(over='raise', invalid='raise'):
        for w, b in WEIGHTS[:-1]:
            x = np.maximum(x @ w + b, 0)

        w, b = WEIGHTS[-1]
        logit = float((x @ w + b).item())

    p1 = (
        1 / (1 + math.exp(-logit))
        if logit >= 0
        else math.exp(logit) / (1 + math.exp(logit))
    )

    p0 = 1 - p1

    category = int(p1 >= THRESHOLD)

    return {
        'category': category,
        'label': CLASS_NAMES[category],
        'p0': p0 * 100,
        'p1': p1 * 100,
        'score': (p1 if category else p0) * 100
    }


# ==========================================
# HTML + CSS + JAVASCRIPT
# ==========================================

HTML = r'''<!doctype html>

<html lang="en">

<head>

<meta charset="utf-8">

<meta name="viewport"
      content="width=device-width, initial-scale=1">

<title>Neural Insight | ANN Classifier</title>

<style>

:root {
    color-scheme: dark;
    --bg: #080d1b;
    --panel: #111a2c;
    --line: #263650;
    --ink: #eff5ff;
    --muted: #a2b2cb;
    --cyan: #5eead4;
    --violet: #a78bfa;
    --blue: #60a5fa;
}

* {
    box-sizing: border-box;
}

body {
    margin: 0;
    font-family: Inter, 'Segoe UI', system-ui, sans-serif;
    color: var(--ink);
    background:
        radial-gradient(
            ellipse at 10% 0%,
            #18264c 0,
            transparent 45%
        ),
        radial-gradient(
            ellipse at 95% 30%,
            #2a1646 0,
            transparent 45%
        ),
        var(--bg);
    min-height: 100vh;
    line-height: 1.5;
}

body:before {
    content: '';
    position: fixed;
    inset: 0;
    pointer-events: none;
    background-image:
        linear-gradient(#8298cc08 1px, transparent 1px),
        linear-gradient(90deg, #8298cc08 1px, transparent 1px);
    background-size: 42px 42px;
    mask-image: linear-gradient(black, transparent 90%);
}

.shell {
    position: relative;
    max-width: 1180px;
    margin: auto;
    padding: 28px 24px 48px;
}

.nav {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    border-bottom: 1px solid var(--line);
    padding-bottom: 20px;
}

.brand {
    display: flex;
    align-items: center;
    gap: 12px;
    font-weight: 800;
    letter-spacing: -.03em;
    font-size: 21px;
}

.logo {
    display: grid;
    place-items: center;
    width: 42px;
    height: 42px;
    border: 1px solid #5eead477;
    border-radius: 13px;
    background: #5eead419;
    color: var(--cyan);
}

.live {
    font-size: 12px;
    color: var(--cyan);
    display: flex;
    align-items: center;
    gap: 8px;
}

.dot {
    width: 8px;
    height: 8px;
    background: var(--cyan);
    border-radius: 50%;
    animation: pulse 2s infinite;
}

.hero {
    padding: 42px 0 25px;
    animation: appear .65s both;
}

.eyebrow {
    text-transform: uppercase;
    color: var(--cyan);
    font-size: 11px;
    font-weight: 800;
    letter-spacing: .2em;
}

h1 {
    font-size: clamp(35px, 5.6vw, 62px);
    line-height: 1.05;
    letter-spacing: -.06em;
    margin: 13px 0;
}

h1 span {
    background: linear-gradient(
        110deg,
        #6ee7d8,
        #7cb5ff,
        #c4a4ff
    );
    color: transparent;
    background-clip: text;
}

.hero p, .muted {
    color: var(--muted);
}

.hero p {
    max-width: 660px;
    margin: 0;
    font-size: 16px;
}

.metrics {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 12px;
    margin: 5px 0 22px;
}

.metric {
    border: 1px solid var(--line);
    background: #111b2cbb;
    border-radius: 15px;
    padding: 15px 19px;
    animation: appear .65s both;
}

.metric:nth-child(2) {
    animation-delay: .1s;
}

.metric:nth-child(3) {
    animation-delay: .2s;
}

.metric strong {
    font-size: 25px;
    display: block;
    letter-spacing: -.04em;
}

.metric span {
    font-size: 12px;
    color: var(--muted);
}

.layout {
    display: grid;
    grid-template-columns:
        minmax(0, 1.6fr)
        minmax(0, 1fr);
    gap: 18px;
    align-items: start;
}

.panel {
    background: linear-gradient(
        145deg,
        #162136e8,
        #101828e8
    );
    border: 1px solid var(--line);
    border-radius: 21px;
    padding: 24px;
    box-shadow: 0 20px 65px #0004;
    animation: appear .6s .1s both;
}

.panel h2 {
    font-size: 20px;
    letter-spacing: -.035em;
    margin: 0 0 4px;
}

.panel p {
    font-size: 13px;
    margin: 0 0 18px;
}

.inputs {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 14px;
}

.field {
    min-width: 0;
}

label {
    display: block;
    font-size: 12px;
    color: #c7d5ed;
    margin: 0 0 6px;
    font-weight: 600;
}

label span {
    color: #7185a7;
    font-size: 10px;
    margin-right: 5px;
    font-variant-numeric: tabular-nums;
}

input {
    width: 100%;
    border: 1px solid #31405c;
    border-radius: 10px;
    background: #0a1221;
    color: var(--ink);
    padding: 12px;
    font-size: 15px;
    outline: none;
    transition: .2s;
}

input:focus {
    border-color: var(--cyan);
    box-shadow: 0 0 0 3px #5eead41b;
}

input::placeholder {
    color: #6e819f;
}

.notice {
    font-size: 12px;
    color: #d4c7a7;
    padding: 12px 14px;
    background: #d6a34c0d;
    border: 1px solid #d6a34c36;
    border-radius: 12px;
    margin: 18px 0;
}

.actions {
    display: flex;
    gap: 9px;
    flex-wrap: wrap;
}

.button {
    border: 1px solid #354663;
    border-radius: 11px;
    background: #17243a;
    color: var(--ink);
    padding: 11px 16px;
    font-weight: 700;
    font-size: 13px;
    cursor: pointer;
    transition: transform .2s, background .2s;
}

.button:hover {
    transform: translateY(-2px);
    background: #22324e;
}

.primary {
    flex: 1;
    background: linear-gradient(
        110deg,
        #5eead4,
        #78a7ff
    );
    border: none;
    color: #071525;
    padding: 13px 20px;
    box-shadow: 0 6px 25px #5eead424;
}

.primary:hover {
    background: linear-gradient(
        110deg,
        #8bf7e7,
        #a1c3ff
    );
}

.button:focus-visible {
    outline: 2px solid var(--cyan);
    outline-offset: 3px;
}

.error {
    padding: 11px 14px;
    border: 1px solid #f8717166;
    color: #fecaca;
    background: #f8717110;
    border-radius: 10px;
    margin-bottom: 15px;
    font-size: 13px;
}

.result-panel {
    position: sticky;
    top: 18px;
}

.network {
    width: 100%;
    height: 122px;
    display: block;
    margin: 8px auto 16px;
}

.network line {
    stroke: #50668c;
    stroke-width: 1;
    opacity: .6;
}

.network circle {
    fill: #132d45;
    stroke: #66d8cf;
    stroke-width: 1.4;
}

.network circle.active {
    animation: node 2s ease-in-out infinite alternate;
    fill: #4ac7bd;
}

.empty {
    padding: 19px 10px;
    text-align: center;
    border: 1px dashed #384a67;
    border-radius: 15px;
    color: var(--muted);
    font-size: 13px;
}

.result {
    border: 1px solid var(--accent);
    border-radius: 17px;
    background: color-mix(
        in srgb,
        var(--accent) 8%,
        transparent
    );
    padding: 18px;
    text-align: center;
    animation: appear .45s both;
    overflow-wrap: anywhere;
}

.result .tag {
    color: var(--accent);
    font-size: 11px;
    font-weight: 800;
    letter-spacing: .14em;
    text-transform: uppercase;
}

.result h3 {
    font-size: clamp(24px, 3vw, 34px);
    line-height: 1.15;
    margin: 9px 0;
    letter-spacing: -.045em;
}

.ring {
    width: 128px;
    height: 128px;
    border-radius: 50%;
    background: conic-gradient(
        var(--accent) var(--score),
        #24324a 0
    );
    padding: 8px;
    margin: 17px auto;
    animation: pop .6s both;
}

.ring-inner {
    width: 100%;
    height: 100%;
    border-radius: 50%;
    display: grid;
    place-content: center;
    background: #121b2c;
}

.ring-inner strong {
    font-size: 26px;
    line-height: 1.1;
}

.ring-inner small {
    font-size: 10px;
    color: var(--muted);
    margin-top: 5px;
}

.bars {
    margin-top: 19px;
}

.bar-label {
    display: flex;
    justify-content: space-between;
    gap: 8px;
    font-size: 12px;
    margin: 12px 0 6px;
    color: #d6e2f7;
}

.track {
    height: 8px;
    border-radius: 99px;
    background: #27344b;
    overflow: hidden;
}

.fill {
    height: 100%;
    border-radius: 99px;
    background: var(--accent);
    width: var(--w);
    transform-origin: left;
    animation: grow .85s ease-out both;
}

.subnote {
    font-size: 11px !important;
    color: var(--muted);
    margin: 15px 0 0 !important;
}

.architecture {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 5px;
    margin-top: 18px;
}

.architecture div {
    padding: 8px 4px;
    min-width: 0;
    flex: 1;
    text-align: center;
    border: 1px solid #30425e;
    background: #0e1829;
    border-radius: 9px;
    font-size: 10px;
    color: var(--muted);
}

.architecture b {
    display: block;
    color: var(--ink);
    font-size: 16px;
}

.architecture span {
    color: #64819e;
}

footer {
    padding: 25px 0 0;
    text-align: center;
    color: #8395b4;
    font-size: 11px;
}

.loading .spinner {
    display: inline-block;
    width: 13px;
    height: 13px;
    border: 2px solid #07152544;
    border-top-color: #071525;
    border-radius: 50%;
    animation: spin .6s linear infinite;
    margin-right: 7px;
    vertical-align: -2px;
}


/* ==========================================
   ANIMATIONS
========================================== */

@keyframes spin {
    to {
        transform: rotate(360deg);
    }
}

@keyframes pulse {
    0%, 100% {
        box-shadow: 0 0 0 0 #5eead455;
    }
    50% {
        box-shadow: 0 0 0 6px #5eead400;
    }
}

@keyframes appear {
    from {
        opacity: 0;
        transform: translateY(15px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

@keyframes pop {
    from {
        opacity: .3;
        transform: scale(.8);
    }
    to {
        opacity: 1;
        transform: scale(1);
    }
}

@keyframes grow {
    from {
        transform: scaleX(0);
    }
    to {
        transform: scaleX(1);
    }
}

@keyframes node {
    to {
        filter: drop-shadow(0 0 7px #5eead4);
        opacity: .55;
    }
}


/* ==========================================
   RESPONSIVE DESIGN
========================================== */

@media (max-width: 780px) {
    .layout {
        grid-template-columns: 1fr;
    }

    .result-panel {
        position: static;
    }

    .shell {
        padding: 20px 15px 30px;
    }

    .panel {
        padding: 19px;
    }

    .hero {
        padding-top: 32px;
    }
}

@media (max-width: 410px) {
    .inputs {
        grid-template-columns: 1fr;
    }

    .metric {
        padding: 10px;
    }

    .metric strong {
        font-size: 21px;
    }

    .brand {
        font-size: 17px;
    }

    .live {
        font-size: 10px;
    }

    .actions .primary {
        flex-basis: 100%;
    }
}

@media (prefers-reduced-motion: reduce) {
    *, *:before, *:after {
        animation: none !important;
        transition: none !important;
        scroll-behavior: auto !important;
    }
}

</style>

</head>

<body>

<main class="shell">

<header class="nav">

    <div class="brand">

        <div class="logo">

            <svg width="26"
                 height="26"
                 viewBox="0 0 32 32"
                 fill="none"
                 stroke="currentColor"
                 stroke-width="1.6">

                <path d="M6 7l10 9L6 25M6 7l20 9L6 25M16 16l10-9m-10 9l10 9"/>

                <circle cx="6" cy="7" r="3" fill="#102a36"/>
                <circle cx="6" cy="25" r="3" fill="#102a36"/>
                <circle cx="16" cy="16" r="3" fill="#102a36"/>
                <circle cx="26" cy="7" r="3" fill="#102a36"/>
                <circle cx="26" cy="25" r="3" fill="#102a36"/>

            </svg>

        </div>

        Neural Insight

    </div>

    <div class="live">
        <span class="dot"></span>
        Model loaded
    </div>

</header>


<section class="hero">

    <div class="eyebrow">
        Artificial neural network / inference studio
    </div>

    <h1>
        From data to <span>decisions.</span>
    </h1>

    <p>
        Enter your model-ready features and explore the
        predicted category and the two class scores
        from your trained ANN.
    </p>

</section>


<div class="metrics">

    <div class="metric">
        <strong>11</strong>
        <span>Input features</span>
    </div>

    <div class="metric">
        <strong>2</strong>
        <span>Output categories</span>
    </div>

    <div class="metric">
        <strong>0.50</strong>
        <span>Decision threshold</span>
    </div>

</div>


<div class="layout">

<section class="panel">

    <h2>Input parameters</h2>

    <p class="muted">
        Provide numerical values in the exact order
        used for training.
    </p>

    {% if error %}

    <div class="error" role="alert">
        {{ error }}
    </div>

    {% endif %}


    <form method="post" id="prediction-form">

        <div class="inputs">

            {% for name in features %}

            <div class="field">

                <label for="f{{ loop.index0 }}">
                    <span>
                        {{ '%02d'|format(loop.index) }}
                    </span>
                    {{ name }}
                </label>

                <input
                    id="f{{ loop.index0 }}"
                    name="f{{ loop.index0 }}"
                    type="number"
                    step="any"
                    required
                    value="{{ values[loop.index0] }}"
                    placeholder="Enter value"
                >

            </div>

            {% endfor %}

        </div>


        <div class="notice">
            Use the same feature encoding and scaling as
            training. Zero-fill is for demonstration only;
            it does not represent a real observation.
        </div>


        <div class="actions">

            <button
                type="submit"
                class="button primary"
                id="predict">

                <span class="spinner"></span>

                <span id="button-text">
                    Run classification &rarr;
                </span>

            </button>

            <button
                type="button"
                class="button"
                id="example">

                Fill zeros

            </button>

            <button
                type="button"
                class="button"
                id="reset">

                Clear

            </button>

        </div>

    </form>

</section>


<aside class="panel result-panel">

    <h2>Prediction output</h2>

    <p class="muted">
        Binary category &middot; model scores
    </p>


    <svg class="network"
         viewBox="0 0 280 116"
         aria-label="Illustrative neural network"
         role="img">

        <g>

        {% for a in [16,44,72,100] %}
            {% for b in [25,58,91] %}

                <line x1="35"
                      y1="{{ a }}"
                      x2="105"
                      y2="{{ b }}"/>

            {% endfor %}
        {% endfor %}


        {% for a in [25,58,91] %}
            {% for b in [34,82] %}

                <line x1="105"
                      y1="{{ a }}"
                      x2="175"
                      y2="{{ b }}"/>

            {% endfor %}
        {% endfor %}


        {% for a in [34,82] %}

            <line x1="175"
                  y1="{{ a }}"
                  x2="245"
                  y2="58"/>

        {% endfor %}

        </g>


        {% for x,ys in [
            (35,[16,44,72,100]),
            (105,[25,58,91]),
            (175,[34,82]),
            (245,[58])
        ] %}

            {% for y in ys %}

                <circle
                    class="{{ 'active' if result else '' }}"
                    cx="{{ x }}"
                    cy="{{ y }}"
                    r="{{ 8 if x == 245 else 5 }}"
                    style="animation-delay:{{ loop.index * 0.18 }}s"
                />

            {% endfor %}

        {% endfor %}

    </svg>


    {% if result %}

    <div id="result" aria-live="polite">

        <div class="result"
             style="
             --accent:{{ '#a78bfa' if result.category else '#5eead4' }};
             --score:{{ '%.3f'|format(result.score) }}%;
             ">

            <div class="tag">
                Predicted class {{ result.category }}
            </div>

            <h3>
                {{ result.label }}
            </h3>

            <div class="ring">

                <div class="ring-inner">

                    <strong>
                        {{ '%.1f'|format(result.score) }}%
                    </strong>

                    <small>
                        Predicted class score
                    </small>

                </div>

            </div>

        </div>


        <div class="bars">

            <div class="bar-label">

                <span>{{ classes[0] }}</span>

                <b>{{ '%.2f'|format(result.p0) }}%</b>

            </div>

            <div class="track">

                <div class="fill"
                     style="--w:{{ result.p0 }}%;--accent:#5eead4">
                </div>

            </div>


            <div class="bar-label">

                <span>{{ classes[1] }}</span>

                <b>{{ '%.2f'|format(result.p1) }}%</b>

            </div>

            <div class="track">

                <div class="fill"
                     style="--w:{{ result.p1 }}%;--accent:#a78bfa">
                </div>

            </div>

        </div>

        <p class="subnote">
            Scores are model outputs, not verified
            real-world accuracy or calibrated confidence.
        </p>

    </div>

    {% else %}

    <div class="empty">
        Your predicted category will appear here
        after classification.
    </div>

    {% endif %}


    <div class="architecture">

        <div>
            <b>11</b>
            Input
        </div>

        <span>&rsaquo;</span>

        <div>
            <b>8</b>
            ReLU
        </div>

        <span>&rsaquo;</span>

        <div>
            <b>7</b>
            ReLU
        </div>

        <span>&rsaquo;</span>

        <div>
            <b>1</b>
            Sigmoid
        </div>

    </div>

</aside>

</div>


<footer>
    Neural Insight &middot;
    Flask + NumPy &middot;
    Trained ANN inference
</footer>

</main>


<script>

const form = document.getElementById('prediction-form');

document.getElementById('example').addEventListener(
    'click',
    () => {
        form.querySelectorAll('input').forEach(
            i => i.value = '0'
        );
    }
);

document.getElementById('reset').addEventListener(
    'click',
    () => {
        location.href = location.pathname;
    }
);

form.addEventListener('submit', () => {

    const b = document.getElementById('predict');

    b.classList.add('loading');

    b.disabled = true;

    document.getElementById('button-text').textContent =
        'Classifying...';

});

if (
    document.getElementById('result')
    && window.matchMedia('(max-width:780px)').matches
) {
    document.getElementById('result').scrollIntoView({
        block: 'center',
        behavior: window.matchMedia(
            '(prefers-reduced-motion: reduce)'
        ).matches ? 'instant' : 'smooth'
    });
}

</script>

</body>

</html>'''


# ==========================================
# FLASK ROUTES
# ==========================================

@app.route('/', methods=['GET', 'POST'])
def index():

    values = [''] * 11
    result = None
    error = None
    status = 200

    if request.method == 'POST':

        values = [
            request.form.get(f'f{i}', '').strip()
            for i in range(11)
        ]

        try:

            numbers = [float(v) for v in values]

            if any(
                not math.isfinite(v)
                or abs(v) > np.finfo(np.float32).max
                for v in numbers
            ):
                raise ValueError('Input out of range.')

            result = predict(numbers)

        except (
            ValueError,
            OverflowError,
            FloatingPointError
        ):

            error = (
                'Enter 11 valid, finite numbers '
                'within the model numerical range.'
            )

            status = 400

    return render_template_string(
        HTML,
        features=FEATURE_NAMES,
        classes=CLASS_NAMES,
        values=values,
        result=result,
        error=error
    ), status


@app.get('/health')
def health():
    return {
        'status': 'ok',
        'model': 'annclassification',
        'inputs': 11,
        'classes': 2
    }


# ==========================================
# START APPLICATION
# ==========================================

if __name__ == '__main__':

    import os

    app.run(
        host='0.0.0.0',
        port=int(os.environ.get('PORT', '5000')),
        debug=False
    )
