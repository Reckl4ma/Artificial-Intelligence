const input = document.getElementById("input");
const sendBtn = document.getElementById("sendBtn");

const tokenRange = document.getElementById("tokenRange");
const tokenValue = document.getElementById("tokenValue");

const temperatureRange = document.getElementById("temperatureRange");
const temperatureValue = document.getElementById("temperatureValue");

const strategySelect = document.getElementById("strategySelect");

const canvas = document.getElementById("canvas");
const visualArea = document.getElementById("visualArea");
const startHint = document.getElementById("startHint");

const inputPanel = document.getElementById("inputPanel");
const collapseInputBtn = document.getElementById("collapseInputBtn");

let zoom = 1;
let panX = 0;
let panY = 0;

let isDragging = false;
let lastMouseX = 0;
let lastMouseY = 0;

const minZoom = 0.3;
const maxZoom = 1.6;

tokenValue.innerText = tokenRange.value;
temperatureValue.innerText = Number(temperatureRange.value).toFixed(1);

tokenRange.addEventListener("input", function () {
    tokenValue.innerText = tokenRange.value;
});

temperatureRange.addEventListener("input", function () {
    temperatureValue.innerText = Number(temperatureRange.value).toFixed(1);
});

collapseInputBtn.addEventListener("click", function () {
    inputPanel.classList.toggle("collapsed");

    if (inputPanel.classList.contains("collapsed")) {
        collapseInputBtn.innerText = "▲";
    } else {
        collapseInputBtn.innerText = "▼";
    }
});

sendBtn.addEventListener("click", function () {
    if (sendBtn.classList.contains("restart-mode")) {
        location.reload();
        return;
    }

    const text = input.value.trim();

    if (!text) {
        return;
    }

    input.disabled = true;
    tokenRange.disabled = true;
    temperatureRange.disabled = true;
    strategySelect.disabled = true;

    sendBtn.innerText = "Перезапустить";
    sendBtn.classList.add("restart-mode");

    zoom = 1;
    panX = 0;
    panY = 0;

    visualArea.innerHTML = "";
    startHint.style.display = "none";
    updateCanvasTransform();

    addBlock("1", "Запрос", text);

    fetch("/generate_debug", {
        method: "POST",
        headers: {
            "Content-Type": "application/json"
        },
        body: JSON.stringify({
            text: text,
            max_token: Number(tokenRange.value),
            temperature: Number(temperatureRange.value),
            strategy: strategySelect.value
        })
    })
    .then(response => response.json())
    .then(data => {
        addTokensBlock(data.tokens);
        addIdsBlock(data.token_ids);

        addEmbeddingStage(
            data.vectors,
            data.positional_encoding,
            data.input_vectors
        );

        addTransformerAttentionStage(data.transformer);
        addTransformerFeedForwardStage(data.transformer);

        addLogitsStage(data.lm_head);
        addSamplingStage(data.sampling, data.answer);
    })
    .catch(error => {
        addBlock("Ошибка", "Не удалось получить данные", "Проверь FastAPI-консоль.");
        console.error(error);
    });
});

canvas.addEventListener("wheel", function (event) {
    event.preventDefault();

    const oldZoom = zoom;

    if (event.deltaY > 0) {
        zoom -= 0.08;
    } else {
        zoom += 0.08;
    }

    if (zoom < minZoom) {
        zoom = minZoom;
    }

    if (zoom > maxZoom) {
        zoom = maxZoom;
    }

    const canvasRect = canvas.getBoundingClientRect();

    const mouseX = event.clientX - canvasRect.left - canvasRect.width / 2;
    const mouseY = event.clientY - canvasRect.top - canvasRect.height / 2;

    const zoomRatio = zoom / oldZoom;

    panX = mouseX - (mouseX - panX) * zoomRatio;
    panY = mouseY - (mouseY - panY) * zoomRatio;

    updateCanvasTransform();
});

canvas.addEventListener("mousedown", function (event) {
    if (event.button !== 0) {
        return;
    }

    isDragging = true;
    lastMouseX = event.clientX;
    lastMouseY = event.clientY;

    canvas.classList.add("dragging");
});

window.addEventListener("mousemove", function (event) {
    if (!isDragging) {
        return;
    }

    const dx = event.clientX - lastMouseX;
    const dy = event.clientY - lastMouseY;

    panX += dx;
    panY += dy;

    lastMouseX = event.clientX;
    lastMouseY = event.clientY;

    updateCanvasTransform();
});

window.addEventListener("mouseup", function () {
    isDragging = false;
    canvas.classList.remove("dragging");
});

function updateCanvasTransform() {
    visualArea.style.transform =
        `translate(calc(-50% + ${panX}px), calc(-50% + ${panY}px)) scale(${zoom})`;
}

function appendVisualElement(element) {
    if (visualArea.children.length > 0) {
        const arrow = document.createElement("div");
        arrow.className = "flow-arrow";
        arrow.innerText = "→";
        visualArea.appendChild(arrow);
    }

    visualArea.appendChild(element);
}

function addBlock(number, title, content) {
    const block = document.createElement("div");
    block.className = "visual-block";

    block.innerHTML = `
        <div class="visual-block-head">
            <span>${number}</span>
            <h3>${title}</h3>
        </div>
        <div class="visual-block-content">${escapeHtml(content)}</div>
    `;

    appendVisualElement(block);
}

function addTokensBlock(tokens) {
    const block = document.createElement("div");
    block.className = "visual-block";

    const tokensHtml = tokens.map(token => {
        return `<span class="token-chip">${escapeHtml(token)}</span>`;
    }).join("");

    block.innerHTML = `
        <div class="visual-block-head">
            <span>2.1</span>
            <h3>Запрос разбивается на токены</h3>
        </div>
        <div class="tokens-list">${tokensHtml}</div>
    `;

    appendVisualElement(block);
}

function addIdsBlock(ids) {
    const block = document.createElement("div");
    block.className = "visual-block";

    const idsHtml = ids.map(id => {
        return `<span class="id-chip">${id}</span>`;
    }).join("");

    block.innerHTML = `
        <div class="visual-block-head">
            <span>2.2</span>
            <h3>Токены заменяются на id</h3>
        </div>
        <div class="tokens-list">${idsHtml}</div>
    `;

    appendVisualElement(block);
}

function addEmbeddingStage(vectors, positionalEncoding, inputVectors) {
    const block = document.createElement("div");
    block.className = "visual-block embedding-stage";

    block.innerHTML = `
        <div class="visual-block-head">
            <span>3</span>
            <h3>Embedding</h3>
        </div>

        <p class="block-note">
            
        </p>

        <div class="embedding-diagram-wrapper">
            <div class="embedding-diagram-canvas">
                ${buildEmbeddingArrowSvg()}

                ${createVectorNode(
                    "3.1",
                    "Embedding-векторы",
                    "Каждому id соответствует embedding-вектор.",
                    vectors,
                    "vector",
                    "node-emb31"
                )}

                ${createVectorNode(
                    "3.2",
                    "Sinusoidal positional encoding",
                    "Для каждой позиции строится позиционный вектор.",
                    positionalEncoding,
                    "position_vector",
                    "node-emb32"
                )}

                ${createVectorNode(
                    "3.3",
                    "Входная матрица X",
                    "Сумма embedding-вектора и positional encoding.",
                    inputVectors,
                    "input_vector",
                    "node-emb33"
                )}
            </div>
        </div>
    `;

    appendVisualElement(block);

    requestAnimationFrame(function () {
        layoutEmbeddingStage(block);
    });
}

const STAGE3_VISIBLE_ITEMS = 6;
const STAGE4_VISIBLE_ROWS = 6;

const STAGE4_MAX_ROWS = 6;
const STAGE4_MAX_COLS = 6;

const STAGE5_SMALL_ROWS = 6;
const STAGE5_SMALL_COLS = 6;

const STAGE5_BIG_ROWS = 6;
const STAGE5_BIG_COLS = 12;

function limitStage3Items(items, vectorFieldName) {
    if (!Array.isArray(items)) {
        return [];
    }

    const result = items.slice(0, STAGE3_VISIBLE_ITEMS).map(item => ({
        token: item.token,
        id: item.id,
        [vectorFieldName]: item[vectorFieldName]
    }));

    if (items.length > STAGE3_VISIBLE_ITEMS) {
        result.push({
            token: "...",
            id: "...",
            [vectorFieldName]: ["..."]
        });
    }

    return result;
}

function createVectorNode(number, title, note, items, vectorFieldName, extraClass = "") {
    const visibleItems = limitStage3Items(items, vectorFieldName);

    const rowsHtml = visibleItems.map(item => {
        const vector = item[vectorFieldName] || ["..."];

        return `
            <div class="vector-row">
                <div class="vector-token">
                    <span class="token-chip">${escapeHtml(String(item.token))}</span>
                    <span class="id-chip">${escapeHtml(String(item.id))}</span>
                </div>
                <code>[${vector.map(v => escapeHtml(String(v))).join(", ")}]</code>
            </div>
        `;
    }).join("");

    return `
        <div class="embedding-node ${extraClass}">
            <div class="visual-block-head">
                <span>${number}</span>
                <h3>${escapeHtml(title)}</h3>
            </div>
            <p class="node-subtitle">${escapeHtml(note)}</p>
            <div class="vector-list">
                ${rowsHtml}
            </div>
        </div>
    `;
}

function addTransformerAttentionStage(transformerLayers) {
    if (!transformerLayers || transformerLayers.length === 0) {
        return;
    }

    const firstLayer = transformerLayers[0];
    const attention = firstLayer.attention || {};

    const xNorm = getMatrixFromDebug(firstLayer, ["X_norm", "x_norm"]);
    const x1 = getMatrixFromDebug(firstLayer, ["X1", "x1"]);

    const q = getMatrixFromDebug(attention, ["Q", "q"]);
    const k = getMatrixFromDebug(attention, ["K", "k"]);
    const v = getMatrixFromDebug(attention, ["V", "v"]);
    const scores = getMatrixFromDebug(attention, ["scores"]);
    const scaling = getMatrixFromDebug(attention, ["scaling", "scaling_scores"]);
    const masked = getMatrixFromDebug(attention, ["causal_mask", "masked_scores"]);
    const softmax = getMatrixFromDebug(attention, ["softmax"]);
    const z = getMatrixFromDebug(attention, ["Z", "z"]);

    const block = document.createElement("div");
    block.className = "visual-block transformer-stage";

    block.innerHTML = `
        <div class="visual-block-head">
            <span>4</span>
            <h3>Transformer block (Self-Attention)— слой ${escapeHtml(String(firstLayer.layer ?? 1))}</h3>
        </div>

        <p class="block-note">
            
        </p>

        <div class="diagram-wrapper">
            <div class="diagram-canvas">
                ${buildTransformerArrowSvg()}

                ${createMatrixNode("4.1", "X_norm", "Нормализуем значения матрицы", xNorm, "node-xnorm", STAGE4_MAX_ROWS, STAGE4_MAX_COLS, "attention-node", "", true)}
                ${createMatrixNode("4.2", "Q", "Query-матрица", q, "node-q", STAGE4_MAX_ROWS, STAGE4_MAX_COLS, "attention-node", "", true)}
                ${createMatrixNode("4.3", "K", "Key-матрица", k, "node-k", STAGE4_MAX_ROWS, STAGE4_MAX_COLS, "attention-node", "", true)}
                ${createMatrixNode("4.4", "V", "Value-матрица", v, "node-v", STAGE4_MAX_ROWS, STAGE4_MAX_COLS, "attention-node", "", true)}
                ${createMatrixNode("4.5", "scores", "Q × Kᵀ", scores, "node-scores", STAGE4_MAX_ROWS, STAGE4_MAX_COLS, "attention-node", "", true)}
                ${createMatrixNode("4.6", "scaling_scores", "scores / √d", scaling, "node-scale", STAGE4_MAX_ROWS, STAGE4_MAX_COLS, "attention-node", "", true)}
                ${createMatrixNode("4.7", "masked_scores", "Применяем causal mask", masked, "node-mask", STAGE4_MAX_ROWS, STAGE4_MAX_COLS, "attention-node", "", true)}
                ${createMatrixNode("4.8", "softmax", "Нормализованные веса внимания", softmax, "node-softmax", STAGE4_MAX_ROWS, STAGE4_MAX_COLS, "attention-node", "", true)}
                ${createMatrixNode("4.9", "Z", "softmax × V", z, "node-z", STAGE4_MAX_ROWS, STAGE4_MAX_COLS, "attention-node", "", true)}
                ${createMatrixNode("4.10", "X1", "X_norm + Z", x1, "node-x1", STAGE4_MAX_ROWS, STAGE4_MAX_COLS, "attention-node", "", true)}
            </div>
        </div>
    `;

    appendVisualElement(block);

    requestAnimationFrame(function () {
        layoutTransformerStage(block);
    });
}

function addTransformerFeedForwardStage(transformerLayers) {
    if (!transformerLayers || transformerLayers.length === 0) {
        return;
    }

    const firstLayer = transformerLayers[0];
    const feedForward = firstLayer.feed_forward || {};

    const xNorm1 = getMatrixFromDebug(firstLayer, ["X_norm_1", "x_norm_1"]);
    const expansion = getMatrixFromDebug(feedForward, ["expansion"]);
    const activated = getMatrixFromDebug(feedForward, ["activated"]);
    const f = getMatrixFromDebug(feedForward, ["F", "f"]);
    const x2 = getMatrixFromDebug(firstLayer, ["X2", "x2"]);

    const block = document.createElement("div");
    block.className = "visual-block feedforward-stage";

    block.innerHTML = `
        <div class="visual-block-head">
            <span>5</span>
            <h3>Transformer block (Feed Forward) — слой ${escapeHtml(String(firstLayer.layer ?? 1))}</h3>
        </div>

        <p class="block-note">
            
        </p>

        <div class="diagram-wrapper">
            <div class="diagram-canvas">
                ${buildFeedForwardArrowSvg()}

                ${createMatrixNode(
                    "5.1",
                    "X_norm_1",
                    "Нормализуем значения матрицы",
                    xNorm1,
                    "node-ff-xnorm1",
                    STAGE5_SMALL_ROWS,
                    STAGE5_SMALL_COLS,
                    "feedforward-node",
                    "ff-xnorm",
                    true
                )}
                ${createMatrixNode(
                    "5.2",
                    "expansion",
                    "Увеличиваем размереность вектора d → 4d.",
                    expansion,
                    "node-ff-expansion large-matrix",
                    STAGE5_BIG_ROWS,
                    STAGE5_BIG_COLS,
                    "feedforward-node",
                    "ff-expansion",
                    true
                )}

                ${createMatrixNode(
                    "5.3",
                    "activated",
                    "Результат после GELU",
                    activated,
                    "node-ff-activated large-matrix",
                    STAGE5_BIG_ROWS,
                    STAGE5_BIG_COLS,
                    "feedforward-node",
                    "ff-activated",
                    true
                )}

                ${createMatrixNode(
                    "5.4",
                    "F",
                    "Обратное сжатие 4d → d.",
                    f,
                    "node-ff-f",
                    STAGE5_SMALL_ROWS,
                    STAGE5_SMALL_COLS,
                    "feedforward-node",
                    "ff-f",
                    true
                )}

                ${createMatrixNode(
                    "5.5",
                    "X2",
                    "X1 + F",
                    x2,
                    "node-ff-x2",
                    STAGE5_SMALL_ROWS,
                    STAGE5_SMALL_COLS,
                    "feedforward-node",
                    "",
                    true
                )}
            </div>
        </div>
    `;

    appendVisualElement(block);

    requestAnimationFrame(function () {
        layoutFeedForwardStage(block);
    });
}

function addLogitsStage(lmHead) {
    const logits = getMatrixFromDebug(lmHead, ["logits"]);

    const block = document.createElement("div");
    block.className = "visual-block logits-block";

    block.innerHTML = `
        <div class="visual-block-head">
            <span>6.1</span>
            <h3>logits</h3>
        </div>

        <p class="block-note">
            Сырые оценки модели для каждого токена.
        </p>

        ${matrixToHtml(logits, 6, 6)}
    `;

    appendVisualElement(block);
}

function addSamplingStage(sampling, answer) {
    const lastLogit = sampling?.last_logit || [];
    const probabilities = sampling?.probabilities || [];
    const topNextTokens = sampling?.top_next_tokens || [];

    const block = document.createElement("div");
    block.className = "visual-block sampling-stage";

    block.innerHTML = `
        <div class="visual-block-head">
            <span>7</span>
            <h3>LanguageModel</h3>
        </div>

        <p class="block-note">

        </p>

        <div class="sampling-diagram-wrapper">
            <div class="sampling-canvas">
                ${buildSamplingArrowSvg()}

                ${createSamplingMatrixNode(
                    "7.1",
                    "last_logit",
                    "Последняя строка logits после деления на temperature.",
                    [lastLogit],
                    1,
                    12,
                    "node-sampling-last-logit"
                )}

                ${createSamplingMatrixNode(
                    "7.2",
                    "probabilities",
                    "Нормализуем значения",
                    [probabilities],
                    1,
                    12,
                    "node-sampling-probabilities"
                )}

                ${createSamplingTopTokensNode(
                    "7.3",
                    "Шансы на следующий токен",
                    "Самые вероятные кандидаты.",
                    topNextTokens,
                    "node-sampling-top"
                )}

                ${createSamplingAnswerNode(
                    "7.4",
                    "Вывод",
                    answer,
                    "node-sampling-answer"
                )}
            </div>
        </div>
    `;

    appendVisualElement(block);

    requestAnimationFrame(function () {
        layoutSamplingStage(block);
    });
}

function buildSamplingArrowSvg() {
    return `
        <svg class="sampling-arrows" viewBox="0 0 2400 700" preserveAspectRatio="none">
            <defs>
                <marker id="arrowHeadSampling" markerWidth="10" markerHeight="10" refX="8" refY="5" orient="auto" markerUnits="userSpaceOnUse">
                    <path d="M1,1 L9,5 L1,9" fill="none" stroke="rgba(56, 189, 248, 0.9)" stroke-width="2.2"></path>
                </marker>
            </defs>
        </svg>
    `;
}

function createSamplingMatrixNode(number, title, subtitle, matrix, maxRows, maxCols, extraClass) {
    return `
        <div class="sampling-node ${extraClass}">
            <div class="visual-block-head">
                <span>${number}</span>
                <h3>${escapeHtml(title)}</h3>
            </div>
            <p class="node-subtitle">${escapeHtml(subtitle)}</p>
            ${matrixToHtml(matrix, maxRows, maxCols)}
        </div>
    `;
}

function createSamplingTopTokensNode(number, title, subtitle, items, extraClass) {
    if (!Array.isArray(items) || items.length === 0) {
        return `
            <div class="sampling-node top-tokens-node ${extraClass}">
                <div class="visual-block-head">
                    <span>${number}</span>
                    <h3>${escapeHtml(title)}</h3>
                </div>
                <p class="node-subtitle">${escapeHtml(subtitle)}</p>
                <div class="empty-value">нет данных</div>
            </div>
        `;
    }

    const maxProbability = Math.max(
        ...items.map(item => Number(item.probability) || 0),
        0.000001
    );

    const rowsHtml = items.map(item => {
        const probability = Number(item.probability) || 0;
        const percent = Number(item.percent) || probability * 100;
        const relativeWidth = Math.max(4, Math.min(100, probability / maxProbability * 100));

        return `
            <div class="candidate-row">
                <div class="candidate-main">
                    <div class="candidate-token">
                        <span class="token-chip">${escapeHtml(String(item.token))}</span>
                        <span class="id-chip">${escapeHtml(String(item.id))}</span>
                    </div>

                    <div class="candidate-values">
                        <strong>${escapeHtml(String(percent))}%</strong>
                        <span>logit: ${escapeHtml(String(item.logit))}</span>
                    </div>
                </div>

                <div class="chance-bar">
                    <div style="width: ${relativeWidth}%"></div>
                </div>
            </div>
        `;
    }).join("");

    return `
        <div class="sampling-node top-tokens-node ${extraClass}">
            <div class="visual-block-head">
                <span>${number}</span>
                <h3>${escapeHtml(title)}</h3>
            </div>
            <p class="node-subtitle">${escapeHtml(subtitle)}</p>
            <div class="candidate-list">
                ${rowsHtml}
            </div>
        </div>
    `;
}

function createSamplingAnswerNode(number, title, answer, extraClass) {
    return `
        <div class="sampling-node answer-node ${extraClass}">
            <div class="visual-block-head">
                <span>${number}</span>
                <h3>${escapeHtml(title)}</h3>
            </div>

            <p class="node-subtitle">Полный ответ нейросети.</p>

            <div class="answer-text">
                ${escapeHtml(answer || "нет данных")}
            </div>
        </div>
    `;
}

function layoutSamplingStage(block) {
    const canvas = block.querySelector(".sampling-canvas");
    const svg = block.querySelector(".sampling-arrows");

    const nodeLastLogit = block.querySelector(".node-sampling-last-logit");
    const nodeProbabilities = block.querySelector(".node-sampling-probabilities");
    const nodeTop = block.querySelector(".node-sampling-top");
    const nodeAnswer = block.querySelector(".node-sampling-answer");

    if (!canvas || !svg || !nodeLastLogit || !nodeProbabilities || !nodeTop || !nodeAnswer) {
        return;
    }

    const padding = 80;
    const horizontalGap = 160;

    const lastW = nodeLastLogit.offsetWidth;
    const lastH = nodeLastLogit.offsetHeight;

    const probW = nodeProbabilities.offsetWidth;
    const probH = nodeProbabilities.offsetHeight;

    const topW = nodeTop.offsetWidth;
    const topH = nodeTop.offsetHeight;

    const answerW = nodeAnswer.offsetWidth;
    const answerH = nodeAnswer.offsetHeight;

    const contentHeight = Math.max(lastH, probH, topH, answerH);
    const centerY = padding + contentHeight / 2;

    const lastX = padding;
    const lastY = centerY - lastH / 2;

    const probX = lastX + lastW + horizontalGap;
    const probY = centerY - probH / 2;

    const topX = probX + probW + horizontalGap;
    const topY = centerY - topH / 2;

    const answerX = topX + topW + horizontalGap;
    const answerY = centerY - answerH / 2;

    setNodePosition(nodeLastLogit, lastX, lastY);
    setNodePosition(nodeProbabilities, probX, probY);
    setNodePosition(nodeTop, topX, topY);
    setNodePosition(nodeAnswer, answerX, answerY);

    const canvasWidth = answerX + answerW + padding;
    const canvasHeight = contentHeight + padding * 2;

    canvas.style.width = `${canvasWidth}px`;
    canvas.style.height = `${canvasHeight}px`;

    block.style.width = `${canvasWidth + 48}px`;

    drawSamplingArrows(svg, {
        canvasWidth,
        canvasHeight,

        lastX,
        lastY,
        lastW,
        lastH,

        probX,
        probY,
        probW,
        probH,

        topX,
        topY,
        topW,
        topH,

        answerX,
        answerY,
        answerW,
        answerH
    });

    requestAnimationFrame(function () {
        const diagramCenterInsideBlock = canvas.offsetTop + centerY;
        const blockCenter = block.offsetHeight / 2;
        const shiftY = blockCenter - diagramCenterInsideBlock;

        block.style.setProperty("--stage7-shift-y", `${shiftY}px`);
    });
}

function drawSamplingArrows(svg, p) {
    const lastCenterY = p.lastY + p.lastH / 2;
    const probCenterY = p.probY + p.probH / 2;
    const topCenterY = p.topY + p.topH / 2;
    const answerCenterY = p.answerY + p.answerH / 2;

    const lastRightX = p.lastX + p.lastW + 12;
    const probLeftX = p.probX - 28;

    const probRightX = p.probX + p.probW + 12;
    const topLeftX = p.topX - 28;

    const topRightX = p.topX + p.topW + 12;
    const answerLeftX = p.answerX - 28;

    svg.setAttribute("viewBox", `0 0 ${p.canvasWidth} ${p.canvasHeight}`);

    svg.innerHTML = `
        <defs>
            <marker id="arrowHeadSampling" markerWidth="10" markerHeight="10" refX="8" refY="5" orient="auto" markerUnits="userSpaceOnUse">
                <path d="M1,1 L9,5 L1,9" fill="none" stroke="rgba(56, 189, 248, 0.9)" stroke-width="2.2"></path>
            </marker>
        </defs>

        <line class="arrow-line"
            x1="${lastRightX}"
            y1="${lastCenterY}"
            x2="${probLeftX}"
            y2="${probCenterY}"
            marker-end="url(#arrowHeadSampling)">
        </line>

        <line class="arrow-line"
            x1="${probRightX}"
            y1="${probCenterY}"
            x2="${topLeftX}"
            y2="${topCenterY}"
            marker-end="url(#arrowHeadSampling)">
        </line>

        <line class="arrow-line"
            x1="${topRightX}"
            y1="${topCenterY}"
            x2="${answerLeftX}"
            y2="${answerCenterY}"
            marker-end="url(#arrowHeadSampling)">
        </line>
    `;
}

function createSimpleMatrixNode(number, title, subtitle, matrix, maxRows, maxCols) {
    return `
        <div class="simple-stage-node">
            <div class="visual-block-head">
                <span>${number}</span>
                <h3>${escapeHtml(title)}</h3>
            </div>
            <p class="node-subtitle">${escapeHtml(subtitle)}</p>
            ${matrixToHtml(matrix, maxRows, maxCols)}
        </div>
    `;
}

function createTopTokensNode(number, title, subtitle, items) {
    if (!Array.isArray(items) || items.length === 0) {
        return `
            <div class="simple-stage-node top-tokens-node">
                <div class="visual-block-head">
                    <span>${number}</span>
                    <h3>${escapeHtml(title)}</h3>
                </div>
                <p class="node-subtitle">${escapeHtml(subtitle)}</p>
                <div class="empty-value">нет данных</div>
            </div>
        `;
    }

    const maxProbability = Math.max(...items.map(item => Number(item.probability) || 0), 0.000001);

    const rowsHtml = items.map(item => {
        const probability = Number(item.probability) || 0;
        const percent = Number(item.percent) || probability * 100;
        const relativeWidth = Math.max(4, Math.min(100, probability / maxProbability * 100));

        return `
            <div class="candidate-row">
                <div class="candidate-main">
                    <div class="candidate-token">
                        <span class="token-chip">${escapeHtml(String(item.token))}</span>
                        <span class="id-chip">${escapeHtml(String(item.id))}</span>
                    </div>

                    <div class="candidate-values">
                        <strong>${escapeHtml(String(percent))}%</strong>
                        <span>logit: ${escapeHtml(String(item.logit))}</span>
                    </div>
                </div>

                <div class="chance-bar">
                    <div style="width: ${relativeWidth}%"></div>
                </div>
            </div>
        `;
    }).join("");

    return `
        <div class="simple-stage-node top-tokens-node">
            <div class="visual-block-head">
                <span>${number}</span>
                <h3>${escapeHtml(title)}</h3>
            </div>
            <p class="node-subtitle">${escapeHtml(subtitle)}</p>
            <div class="candidate-list">
                ${rowsHtml}
            </div>
        </div>
    `;
}

function createAnswerNode(number, title, answer) {
    return `
        <div class="simple-stage-node answer-node">
            <div class="visual-block-head">
                <span>${number}</span>
                <h3>${escapeHtml(title)}</h3>
            </div>

            <p class="node-subtitle">Полный ответ нейросети.</p>

            <div class="answer-text">
                ${escapeHtml(answer || "нет данных")}
            </div>
        </div>
    `;
}

function buildFeedForwardArrowSvg() {
    return `
        <svg class="diagram-arrows" viewBox="0 0 2400 700" preserveAspectRatio="none">
            <defs>
                <marker id="arrowHeadFf" markerWidth="10" markerHeight="10" refX="8" refY="5" orient="auto" markerUnits="userSpaceOnUse">
                    <path d="M1,1 L9,5 L1,9" fill="none" stroke="rgba(56, 189, 248, 0.9)" stroke-width="2.2"></path>
                </marker>
            </defs>
        </svg>
    `;
}

function layoutTransformerStage(block) {
    const canvas = block.querySelector(".diagram-canvas");
    const svg = block.querySelector(".diagram-arrows");

    const nodeXNorm = block.querySelector(".node-xnorm");
    const nodeQ = block.querySelector(".node-q");
    const nodeK = block.querySelector(".node-k");
    const nodeV = block.querySelector(".node-v");
    const nodeScores = block.querySelector(".node-scores");
    const nodeScale = block.querySelector(".node-scale");
    const nodeMask = block.querySelector(".node-mask");
    const nodeSoftmax = block.querySelector(".node-softmax");
    const nodeZ = block.querySelector(".node-z");
    const nodeX1 = block.querySelector(".node-x1");

    if (!canvas || !svg || !nodeXNorm || !nodeQ || !nodeK || !nodeV || !nodeScores || !nodeScale || !nodeMask || !nodeSoftmax || !nodeZ || !nodeX1) {
        return;
    }

    const padding = 80;
    const verticalGap = 28;
    const horizontalGap = 160;

    const xNormW = nodeXNorm.offsetWidth;
    const xNormH = nodeXNorm.offsetHeight;

    const qW = nodeQ.offsetWidth;
    const qH = nodeQ.offsetHeight;

    const kW = nodeK.offsetWidth;
    const kH = nodeK.offsetHeight;

    const vW = nodeV.offsetWidth;
    const vH = nodeV.offsetHeight;

    const scoresW = nodeScores.offsetWidth;
    const scoresH = nodeScores.offsetHeight;

    const scaleW = nodeScale.offsetWidth;
    const scaleH = nodeScale.offsetHeight;

    const maskW = nodeMask.offsetWidth;
    const maskH = nodeMask.offsetHeight;

    const softmaxW = nodeSoftmax.offsetWidth;
    const softmaxH = nodeSoftmax.offsetHeight;

    const zW = nodeZ.offsetWidth;
    const zH = nodeZ.offsetHeight;

    const x1W = nodeX1.offsetWidth;
    const x1H = nodeX1.offsetHeight;

    const qkvColumnWidth = Math.max(qW, kW, vW);
    const qkvColumnHeight = qH + verticalGap + kH + verticalGap + vH;

    const contentHeight = Math.max(
        xNormH,
        qkvColumnHeight,
        scoresH,
        scaleH,
        maskH,
        softmaxH,
        zH,
        x1H
    );

    const centerY = padding + contentHeight / 2;

    const xNormX = padding;
    const xNormY = centerY - xNormH / 2;

    const qkvX = xNormX + xNormW + horizontalGap;
    const qkvTop = padding + (contentHeight - qkvColumnHeight) / 2;

    const qX = qkvX;
    const qY = qkvTop;

    const kX = qkvX;
    const kY = qY + qH + verticalGap;

    const vX = qkvX;
    const vY = kY + kH + verticalGap;

    const scoresX = qkvX + qkvColumnWidth + horizontalGap;
    const scoresY = centerY - scoresH / 2;

    const scaleX = scoresX + scoresW + horizontalGap;
    const scaleY = centerY - scaleH / 2;

    const maskX = scaleX + scaleW + horizontalGap;
    const maskY = centerY - maskH / 2;

    const softmaxX = maskX + maskW + horizontalGap;
    const softmaxY = centerY - softmaxH / 2;

    const zX = softmaxX + softmaxW + horizontalGap;
    const zY = centerY - zH / 2;

    const x1X = zX + zW + horizontalGap;
    const x1Y = centerY - x1H / 2;

    setNodePosition(nodeXNorm, xNormX, xNormY);
    setNodePosition(nodeQ, qX, qY);
    setNodePosition(nodeK, kX, kY);
    setNodePosition(nodeV, vX, vY);
    setNodePosition(nodeScores, scoresX, scoresY);
    setNodePosition(nodeScale, scaleX, scaleY);
    setNodePosition(nodeMask, maskX, maskY);
    setNodePosition(nodeSoftmax, softmaxX, softmaxY);
    setNodePosition(nodeZ, zX, zY);
    setNodePosition(nodeX1, x1X, x1Y);

    const canvasWidth = x1X + x1W + padding;
    const canvasHeight = contentHeight + padding * 2;

    canvas.style.width = `${canvasWidth}px`;
    canvas.style.height = `${canvasHeight}px`;

    block.style.width = `${canvasWidth + 48}px`;

    drawTransformerArrows(svg, {
        canvasWidth, canvasHeight,
        xNormX, xNormY, xNormW, xNormH,
        qX, qY, qW, qH,
        kX, kY, kW, kH,
        vX, vY, vW, vH,
        scoresX, scoresY, scoresW, scoresH,
        scaleX, scaleY, scaleW, scaleH,
        maskX, maskY, maskW, maskH,
        softmaxX, softmaxY, softmaxW, softmaxH,
        zX, zY, zW, zH,
        x1X, x1Y, x1W, x1H
    });

    requestAnimationFrame(function () {
        const diagramCenterInsideBlock = canvas.offsetTop + centerY;
        const blockCenter = block.offsetHeight / 2;
        const shiftY = blockCenter - diagramCenterInsideBlock;
        block.style.setProperty("--stage4-shift-y", `${shiftY}px`);
    });
}

function setNodePosition(node, x, y) {
    node.style.left = `${x}px`;
    node.style.top = `${y}px`;
}

function drawTransformerArrows(svg, p) {
    const xNormCenterY = p.xNormY + p.xNormH / 2;

    const qCenterY = p.qY + p.qH / 2;
    const kCenterY = p.kY + p.kH / 2;
    const vCenterY = p.vY + p.vH / 2;

    const scoresCenterY = p.scoresY + p.scoresH / 2;
    const scaleCenterY = p.scaleY + p.scaleH / 2;
    const maskCenterY = p.maskY + p.maskH / 2;
    const softmaxCenterY = p.softmaxY + p.softmaxH / 2;
    const zCenterY = p.zY + p.zH / 2;
    const x1CenterY = p.x1Y + p.x1H / 2;

    const xNormRightX = p.xNormX + p.xNormW + 12;

    const qLeftX = p.qX - 28;
    const kLeftX = p.kX - 28;
    const vLeftX = p.vX - 28;

    const qRightX = p.qX + p.qW + 12;
    const kRightX = p.kX + p.kW + 12;
    const vRightX = p.vX + p.vW + 12;

    const scoresLeftX = p.scoresX - 28;
    const scoresRightX = p.scoresX + p.scoresW + 12;

    const scaleLeftX = p.scaleX - 28;
    const scaleRightX = p.scaleX + p.scaleW + 12;

    const maskLeftX = p.maskX - 28;
    const maskRightX = p.maskX + p.maskW + 12;

    const softmaxLeftX = p.softmaxX - 28;
    const softmaxRightX = p.softmaxX + p.softmaxW + 12;

    const zLeftX = p.zX - 28;
    const zRightX = p.zX + p.zW + 12;

    const x1LeftX = p.x1X - 28;

    const vBusX = zLeftX - 80;

    svg.setAttribute("viewBox", `0 0 ${p.canvasWidth} ${p.canvasHeight}`);

    svg.innerHTML = `
        <defs>
            <marker id="arrowHeadTf" markerWidth="10" markerHeight="10" refX="8" refY="5" orient="auto" markerUnits="userSpaceOnUse">
                <path d="M1,1 L9,5 L1,9" fill="none" stroke="rgba(56, 189, 248, 0.9)" stroke-width="2.2"></path>
            </marker>
        </defs>

        <line class="arrow-line" x1="${xNormRightX}" y1="${xNormCenterY}" x2="${qLeftX}" y2="${qCenterY}" marker-end="url(#arrowHeadTf)"></line>
        <line class="arrow-line" x1="${xNormRightX}" y1="${xNormCenterY}" x2="${kLeftX}" y2="${kCenterY}" marker-end="url(#arrowHeadTf)"></line>
        <line class="arrow-line" x1="${xNormRightX}" y1="${xNormCenterY}" x2="${vLeftX}" y2="${vCenterY}" marker-end="url(#arrowHeadTf)"></line>

        <line class="arrow-line" x1="${qRightX}" y1="${qCenterY}" x2="${scoresLeftX}" y2="${scoresCenterY}" marker-end="url(#arrowHeadTf)"></line>
        <line class="arrow-line" x1="${kRightX}" y1="${kCenterY}" x2="${scoresLeftX}" y2="${scoresCenterY}" marker-end="url(#arrowHeadTf)"></line>

        <line class="arrow-line" x1="${scoresRightX}" y1="${scoresCenterY}" x2="${scaleLeftX}" y2="${scaleCenterY}" marker-end="url(#arrowHeadTf)"></line>
        <line class="arrow-line" x1="${scaleRightX}" y1="${scaleCenterY}" x2="${maskLeftX}" y2="${maskCenterY}" marker-end="url(#arrowHeadTf)"></line>
        <line class="arrow-line" x1="${maskRightX}" y1="${maskCenterY}" x2="${softmaxLeftX}" y2="${softmaxCenterY}" marker-end="url(#arrowHeadTf)"></line>

        <line class="arrow-line" x1="${softmaxRightX}" y1="${softmaxCenterY}" x2="${zLeftX}" y2="${zCenterY}" marker-end="url(#arrowHeadTf)"></line>

        <path class="arrow-line"
            d="M ${vRightX} ${vCenterY} L ${vBusX} ${vCenterY} L ${vBusX} ${zCenterY} L ${zLeftX} ${zCenterY}"
            marker-end="url(#arrowHeadTf)">
        </path>

        <line class="arrow-line" x1="${zRightX}" y1="${zCenterY}" x2="${x1LeftX}" y2="${x1CenterY}" marker-end="url(#arrowHeadTf)"></line>
    `;
}

function layoutFeedForwardStage(block) {
    const canvas = block.querySelector(".diagram-canvas");
    const svg = block.querySelector(".diagram-arrows");

    const nodeXNorm1 = block.querySelector(".node-ff-xnorm1");
    const nodeExpansion = block.querySelector(".node-ff-expansion");
    const nodeActivated = block.querySelector(".node-ff-activated");
    const nodeF = block.querySelector(".node-ff-f");
    const nodeX2 = block.querySelector(".node-ff-x2");

    if (!canvas || !svg || !nodeXNorm1 || !nodeExpansion || !nodeActivated || !nodeF || !nodeX2) {
        return;
    }

    const padding = 80;
    const horizontalGap = 180;

    const xNorm1W = nodeXNorm1.offsetWidth;
    const xNorm1H = nodeXNorm1.offsetHeight;

    const expansionW = nodeExpansion.offsetWidth;
    const expansionH = nodeExpansion.offsetHeight;

    const activatedW = nodeActivated.offsetWidth;
    const activatedH = nodeActivated.offsetHeight;

    const fW = nodeF.offsetWidth;
    const fH = nodeF.offsetHeight;

    const x2W = nodeX2.offsetWidth;
    const x2H = nodeX2.offsetHeight;

    const contentHeight = Math.max(xNorm1H, expansionH, activatedH, fH, x2H);
    const centerY = padding + contentHeight / 2;

    const xNorm1X = padding;
    const xNorm1Y = centerY - xNorm1H / 2;

    const expansionX = xNorm1X + xNorm1W + horizontalGap;
    const expansionY = centerY - expansionH / 2;

    const activatedX = expansionX + expansionW + horizontalGap;
    const activatedY = centerY - activatedH / 2;

    const fX = activatedX + activatedW + horizontalGap;
    const fY = centerY - fH / 2;

    const x2X = fX + fW + horizontalGap;
    const x2Y = centerY - x2H / 2;

    setNodePosition(nodeXNorm1, xNorm1X, xNorm1Y);
    setNodePosition(nodeExpansion, expansionX, expansionY);
    setNodePosition(nodeActivated, activatedX, activatedY);
    setNodePosition(nodeF, fX, fY);
    setNodePosition(nodeX2, x2X, x2Y);

    const canvasWidth = x2X + x2W + padding;
    const canvasHeight = contentHeight + padding * 2;

    canvas.style.width = `${canvasWidth}px`;
    canvas.style.height = `${canvasHeight}px`;

    block.style.width = `${canvasWidth + 48}px`;

    drawFeedForwardArrows(svg, {
        canvasWidth,
        canvasHeight,

        xNorm1X, xNorm1Y, xNorm1W, xNorm1H,
        expansionX, expansionY, expansionW, expansionH,
        activatedX, activatedY, activatedW, activatedH,
        fX, fY, fW, fH,
        x2X, x2Y, x2W, x2H
    });

    requestAnimationFrame(function () {
        const diagramCenterInsideBlock = canvas.offsetTop + centerY;
        const blockCenter = block.offsetHeight / 2;
        const shiftY = blockCenter - diagramCenterInsideBlock;
        block.style.setProperty("--stage5-shift-y", `${shiftY}px`);
    });
    requestAnimationFrame(function () {
        drawCrossStageArrows();
    });
}

function drawFeedForwardArrows(svg, p) {
    const xNorm1CenterY = p.xNorm1Y + p.xNorm1H / 2;
    const expansionCenterY = p.expansionY + p.expansionH / 2;
    const activatedCenterY = p.activatedY + p.activatedH / 2;
    const fCenterY = p.fY + p.fH / 2;
    const x2CenterY = p.x2Y + p.x2H / 2;

    const xNorm1RightX = p.xNorm1X + p.xNorm1W + 12;
    const expansionLeftX = p.expansionX - 28;
    const expansionRightX = p.expansionX + p.expansionW + 12;
    const activatedLeftX = p.activatedX - 28;
    const activatedRightX = p.activatedX + p.activatedW + 12;
    const fLeftX = p.fX - 28;
    const fRightX = p.fX + p.fW + 12;
    const x2LeftX = p.x2X - 28;

    svg.setAttribute("viewBox", `0 0 ${p.canvasWidth} ${p.canvasHeight}`);

    svg.innerHTML = `
        <defs>
            <marker id="arrowHeadFf" markerWidth="10" markerHeight="10" refX="8" refY="5" orient="auto" markerUnits="userSpaceOnUse">
                <path d="M1,1 L9,5 L1,9" fill="none" stroke="rgba(56, 189, 248, 0.9)" stroke-width="2.2"></path>
            </marker>
        </defs>

        <line class="arrow-line" x1="${xNorm1RightX}" y1="${xNorm1CenterY}" x2="${expansionLeftX}" y2="${expansionCenterY}" marker-end="url(#arrowHeadFf)"></line>
        <line class="arrow-line" x1="${expansionRightX}" y1="${expansionCenterY}" x2="${activatedLeftX}" y2="${activatedCenterY}" marker-end="url(#arrowHeadFf)"></line>
        <line class="arrow-line" x1="${activatedRightX}" y1="${activatedCenterY}" x2="${fLeftX}" y2="${fCenterY}" marker-end="url(#arrowHeadFf)"></line>
        <line class="arrow-line" x1="${fRightX}" y1="${fCenterY}" x2="${x2LeftX}" y2="${x2CenterY}" marker-end="url(#arrowHeadFf)"></line>
    `;
}

function createMatrixNode(
    number,
    title,
    subtitle,
    matrix,
    extraClasses,
    maxRows = 6,
    maxCols = 6,
    nodeClass = "attention-node",
    highlightMode = "",
    forceRowEllipsis = false
) {
    return `
        <div class="${nodeClass} ${extraClasses}">
            <div class="visual-block-head">
                <span>${number}</span>
                <h3>${escapeHtml(title)}</h3>
            </div>
            <p class="node-subtitle">${escapeHtml(subtitle)}</p>
            ${matrixToHtml(matrix, maxRows, maxCols, highlightMode, forceRowEllipsis)}
        </div>
    `;
}

function matrixToHtml(matrix, maxRows = 6, maxCols = 6, highlightMode = "", forceRowEllipsis = false) {
    if (!matrix || matrix.length === 0) {
        return `<div class="matrix-preview"><div class="matrix-row"><span class="matrix-cell">нет данных</span></div></div>`;
    }

    const visibleRows = matrix.slice(0, maxRows);

    const rowsHtml = visibleRows.map((row, rowIndex) => {
        if (!Array.isArray(row)) {
            return `
                <div class="matrix-row">
                    <span class="matrix-cell">${escapeHtml(String(row))}</span>
                </div>
            `;
        }

        const visibleCells = row.slice(0, maxCols);

        const lastVisibleValue = visibleCells[visibleCells.length - 1];
        const rowAlreadyHasEllipsis = String(lastVisibleValue) === "...";

        const rowHasHiddenCells = row.length > maxCols;
        const rowReachedDisplayLimit = row.length >= maxCols;

        const needEllipsis =
            !rowAlreadyHasEllipsis &&
            (
                rowHasHiddenCells ||
                (forceRowEllipsis && rowReachedDisplayLimit)
            );

        const cellsHtml = visibleCells.map((value, cellIndex) => {
            const isEllipsis = String(value) === "...";
            const highlightClass = getMatrixHighlightClass(highlightMode, rowIndex, cellIndex);

            return `
                <span class="matrix-cell${isEllipsis ? " ellipsis" : ""} ${highlightClass}">
                    ${escapeHtml(String(value))}
                </span>
            `;
        }).join("");

        const ellipsisHtml = needEllipsis
            ? `<span class="matrix-cell ellipsis">...</span>`
            : "";

        return `
            <div class="matrix-row">
                ${cellsHtml}
                ${ellipsisHtml}
            </div>
        `;
    }).join("");

    return `<div class="matrix-preview">${rowsHtml}</div>`;
}

function getMatrixHighlightClass(highlightMode, rowIndex, cellIndex) {
    if (rowIndex !== 0) {
        return "";
    }

    if (highlightMode === "ff-xnorm") {
        if (cellIndex === 0) return "hl-blue";
        if (cellIndex === 1) return "hl-green";
        if (cellIndex === 2) return "hl-red";
        return "";
    }

    if (highlightMode === "ff-expansion") {
        if (cellIndex >= 0 && cellIndex <= 3) return "hl-blue";
        if (cellIndex >= 4 && cellIndex <= 7) return "hl-green";
        if (cellIndex >= 8 && cellIndex <= 11) return "hl-red";
        return "";
    }

    if (highlightMode === "ff-activated") {
        if (cellIndex >= 0 && cellIndex <= 3) return "hl-blue";
        if (cellIndex >= 4 && cellIndex <= 7) return "hl-green";
        if (cellIndex >= 8 && cellIndex <= 11) return "hl-red";
        return "";
    }

    if (highlightMode === "ff-f") {
        if (cellIndex === 0) return "hl-blue";
        if (cellIndex === 1) return "hl-green";
        if (cellIndex === 2) return "hl-red";
        return "";
    }

    return "";
}

function getMatrixFromDebug(source, keys) {
    for (const key of keys) {
        if (source && source[key] !== undefined && source[key] !== null) {
            return source[key];
        }
    }
    return [];
}

function buildEmbeddingArrowSvg() {
    return `
        <svg class="embedding-arrows" viewBox="0 0 1800 760" preserveAspectRatio="none">
            <defs>
                <marker id="arrowHeadEmb" markerWidth="10" markerHeight="10" refX="8" refY="5" orient="auto" markerUnits="userSpaceOnUse">
                    <path d="M1,1 L9,5 L1,9" fill="none" stroke="rgba(56, 189, 248, 0.9)" stroke-width="2.2"></path>
                </marker>
            </defs>
        </svg>
    `;
}

function layoutEmbeddingStage(block) {
    const canvas = block.querySelector(".embedding-diagram-canvas");
    const svg = block.querySelector(".embedding-arrows");

    const node31 = block.querySelector(".node-emb31");
    const node32 = block.querySelector(".node-emb32");
    const node33 = block.querySelector(".node-emb33");

    if (!canvas || !svg || !node31 || !node32 || !node33) {
        return;
    }

    const padding = 80;
    const verticalGap = 28;
    const horizontalGap = 180;
    const branchStartX = 60;

    const width31 = node31.offsetWidth;
    const height31 = node31.offsetHeight;

    const width32 = node32.offsetWidth;
    const height32 = node32.offsetHeight;

    const width33 = node33.offsetWidth;
    const height33 = node33.offsetHeight;

    const leftColumnWidth = Math.max(width31, width32);
    const leftColumnHeight = height31 + verticalGap + height32;

    const contentHeight = Math.max(leftColumnHeight, height33);

    const leftX = padding + 180;
    const leftTop = padding + Math.max(0, (contentHeight - leftColumnHeight) / 2);

    const node31X = leftX;
    const node31Y = leftTop;

    const node32X = leftX;
    const node32Y = node31Y + height31 + verticalGap;

    const node33X = node31X + leftColumnWidth + horizontalGap;
    const node33Y = padding + Math.max(0, (contentHeight - height33) / 2);

    node31.style.left = `${node31X}px`;
    node31.style.top = `${node31Y}px`;

    node32.style.left = `${node32X}px`;
    node32.style.top = `${node32Y}px`;

    node33.style.left = `${node33X}px`;
    node33.style.top = `${node33Y}px`;

    const canvasWidth = node33X + width33 + padding;
    const canvasHeight = contentHeight + padding * 2;

    canvas.style.width = `${canvasWidth}px`;
    canvas.style.height = `${canvasHeight}px`;

    block.style.width = `${canvasWidth + 48}px`;

    const branchCenterY = canvasHeight / 2;

    drawEmbeddingArrows(svg, {
        canvasWidth,
        canvasHeight,
        branchStartX,
        startY: branchCenterY,

        node31X,
        node31Y,
        width31,
        height31,

        node32X,
        node32Y,
        width32,
        height32,

        node33X,
        node33Y,
        width33,
        height33
    });

    requestAnimationFrame(function () {
        const branchCenterInsideBlock = canvas.offsetTop + branchCenterY;
        const blockCenter = block.offsetHeight / 2;

        const shiftY = blockCenter - branchCenterInsideBlock;

        block.style.setProperty("--stage3-shift-y", `${shiftY}px`);
    });

    requestAnimationFrame(function () {
        drawCrossStageArrows();
    });
}

function drawEmbeddingArrows(svg, p) {
    const center31Y = p.node31Y + p.height31 / 2;
    const center32Y = p.node32Y + p.height32 / 2;
    const center33Y = p.node33Y + p.height33 / 2;

    const leftTargetX = p.node31X - 28;
    const rightTargetX = p.node33X - 28;

    const from31X = p.node31X + p.width31 + 12;
    const from32X = p.node32X + p.width32 + 12;

    svg.setAttribute("viewBox", `0 0 ${p.canvasWidth} ${p.canvasHeight}`);

    svg.innerHTML = `
        <defs>
            <marker id="arrowHeadEmb" markerWidth="10" markerHeight="10" refX="8" refY="5" orient="auto" markerUnits="userSpaceOnUse">
                <path d="M1,1 L9,5 L1,9" fill="none" stroke="rgba(56, 189, 248, 0.9)" stroke-width="2.2"></path>
            </marker>
        </defs>

        <!-- от 2.2 к 3.1 и 3.2 -->
        <line class="arrow-line"
            x1="${p.branchStartX}"
            y1="${p.startY}"
            x2="${leftTargetX}"
            y2="${center31Y}"
            marker-end="url(#arrowHeadEmb)">
        </line>

        <line class="arrow-line"
            x1="${p.branchStartX}"
            y1="${p.startY}"
            x2="${leftTargetX}"
            y2="${center32Y}"
            marker-end="url(#arrowHeadEmb)">
        </line>

        <!-- от 3.1 и 3.2 к 3.3 -->
        <line class="arrow-line"
            x1="${from31X}"
            y1="${center31Y}"
            x2="${rightTargetX}"
            y2="${center33Y - 45}"
            marker-end="url(#arrowHeadEmb)">
        </line>

        <line class="arrow-line"
            x1="${from32X}"
            y1="${center32Y}"
            x2="${rightTargetX}"
            y2="${center33Y + 45}"
            marker-end="url(#arrowHeadEmb)">
        </line>
    `;
}

function buildTransformerArrowSvg() {
    return `
        <svg class="diagram-arrows" viewBox="0 0 2400 900" preserveAspectRatio="none">
            <defs>
                <marker id="arrowHeadTf" markerWidth="10" markerHeight="10" refX="8" refY="5" orient="auto" markerUnits="userSpaceOnUse">
                    <path d="M1,1 L9,5 L1,9" fill="none" stroke="rgba(56, 189, 248, 0.9)" stroke-width="2.2"></path>
                </marker>
            </defs>
        </svg>
    `;
}

function layoutTransformerStage(block) {
    const canvas = block.querySelector(".diagram-canvas");
    const svg = block.querySelector(".diagram-arrows");

    const nodeXNorm = block.querySelector(".node-xnorm");
    const nodeQ = block.querySelector(".node-q");
    const nodeK = block.querySelector(".node-k");
    const nodeV = block.querySelector(".node-v");
    const nodeScores = block.querySelector(".node-scores");
    const nodeScale = block.querySelector(".node-scale");
    const nodeMask = block.querySelector(".node-mask");
    const nodeSoftmax = block.querySelector(".node-softmax");
    const nodeZ = block.querySelector(".node-z");
    const nodeX1 = block.querySelector(".node-x1");

    if (
        !canvas || !svg ||
        !nodeXNorm || !nodeQ || !nodeK || !nodeV ||
        !nodeScores || !nodeScale || !nodeMask || !nodeSoftmax ||
        !nodeZ || !nodeX1
    ) {
        return;
    }

    const padding = 80;
    const verticalGap = 28;
    const horizontalGap = 180;

    const xNormW = nodeXNorm.offsetWidth;
    const xNormH = nodeXNorm.offsetHeight;

    const qW = nodeQ.offsetWidth;
    const qH = nodeQ.offsetHeight;

    const kW = nodeK.offsetWidth;
    const kH = nodeK.offsetHeight;

    const vW = nodeV.offsetWidth;
    const vH = nodeV.offsetHeight;

    const scoresW = nodeScores.offsetWidth;
    const scoresH = nodeScores.offsetHeight;

    const scaleW = nodeScale.offsetWidth;
    const scaleH = nodeScale.offsetHeight;

    const maskW = nodeMask.offsetWidth;
    const maskH = nodeMask.offsetHeight;

    const softmaxW = nodeSoftmax.offsetWidth;
    const softmaxH = nodeSoftmax.offsetHeight;

    const zW = nodeZ.offsetWidth;
    const zH = nodeZ.offsetHeight;

    const x1W = nodeX1.offsetWidth;
    const x1H = nodeX1.offsetHeight;

    const qkvColumnWidth = Math.max(qW, kW, vW);
    const qkvColumnHeight = qH + verticalGap + kH + verticalGap + vH;

    const contentHeight = Math.max(
        xNormH,
        qkvColumnHeight,
        scoresH,
        scaleH,
        maskH,
        softmaxH,
        zH,
        x1H
    );

    const centerY = padding + contentHeight / 2;

    const xNormX = padding;
    const xNormY = centerY - xNormH / 2;

    const qkvX = xNormX + xNormW + horizontalGap;
    const qkvTop = padding + (contentHeight - qkvColumnHeight) / 2;

    const qX = qkvX;
    const qY = qkvTop;

    const kX = qkvX;
    const kY = qY + qH + verticalGap;

    const vX = qkvX;
    const vY = kY + kH + verticalGap;

    const scoresX = qkvX + qkvColumnWidth + horizontalGap;
    const scoresY = centerY - scoresH / 2;

    const scaleX = scoresX + scoresW + horizontalGap;
    const scaleY = centerY - scaleH / 2;

    const maskX = scaleX + scaleW + horizontalGap;
    const maskY = centerY - maskH / 2;

    const softmaxX = maskX + maskW + horizontalGap;
    const softmaxY = centerY - softmaxH / 2;

    const zX = softmaxX + softmaxW + horizontalGap;
    const zY = centerY - zH / 2;

    const x1X = zX + zW + horizontalGap;
    const x1Y = centerY - x1H / 2;

    setNodePosition(nodeXNorm, xNormX, xNormY);
    setNodePosition(nodeQ, qX, qY);
    setNodePosition(nodeK, kX, kY);
    setNodePosition(nodeV, vX, vY);
    setNodePosition(nodeScores, scoresX, scoresY);
    setNodePosition(nodeScale, scaleX, scaleY);
    setNodePosition(nodeMask, maskX, maskY);
    setNodePosition(nodeSoftmax, softmaxX, softmaxY);
    setNodePosition(nodeZ, zX, zY);
    setNodePosition(nodeX1, x1X, x1Y);

    const canvasWidth = x1X + x1W + padding;
    const canvasHeight = contentHeight + padding * 2;

    canvas.style.width = `${canvasWidth}px`;
    canvas.style.height = `${canvasHeight}px`;

    block.style.width = `${canvasWidth + 48}px`;

    drawTransformerArrows(svg, {
        canvasWidth,
        canvasHeight,

        xNormX,
        xNormY,
        xNormW,
        xNormH,

        qX,
        qY,
        qW,
        qH,

        kX,
        kY,
        kW,
        kH,

        vX,
        vY,
        vW,
        vH,

        scoresX,
        scoresY,
        scoresW,
        scoresH,

        scaleX,
        scaleY,
        scaleW,
        scaleH,

        maskX,
        maskY,
        maskW,
        maskH,

        softmaxX,
        softmaxY,
        softmaxW,
        softmaxH,

        zX,
        zY,
        zW,
        zH,

        x1X,
        x1Y,
        x1W,
        x1H
    });

    requestAnimationFrame(function () {
        const diagramCenterInsideBlock = canvas.offsetTop + centerY;
        const blockCenter = block.offsetHeight / 2;
        const shiftY = blockCenter - diagramCenterInsideBlock;

        block.style.setProperty("--stage4-shift-y", `${shiftY}px`);
    });

    requestAnimationFrame(function () {
        drawCrossStageArrows();
    });
}

function setNodePosition(node, x, y) {
    node.style.left = `${x}px`;
    node.style.top = `${y}px`;
}

function drawTransformerArrows(svg, p) {
    const xNormCenterY = p.xNormY + p.xNormH / 2;

    const qCenterY = p.qY + p.qH / 2;
    const kCenterY = p.kY + p.kH / 2;
    const vCenterY = p.vY + p.vH / 2;

    const scoresCenterY = p.scoresY + p.scoresH / 2;
    const scaleCenterY = p.scaleY + p.scaleH / 2;
    const maskCenterY = p.maskY + p.maskH / 2;
    const softmaxCenterY = p.softmaxY + p.softmaxH / 2;
    const zCenterY = p.zY + p.zH / 2;
    const x1CenterY = p.x1Y + p.x1H / 2;

    const xNormRightX = p.xNormX + p.xNormW + 12;

    const qLeftX = p.qX - 28;
    const kLeftX = p.kX - 28;
    const vLeftX = p.vX - 28;

    const qRightX = p.qX + p.qW + 12;
    const kRightX = p.kX + p.kW + 12;
    const vRightX = p.vX + p.vW + 12;

    const scoresLeftX = p.scoresX - 28;
    const scoresRightX = p.scoresX + p.scoresW + 12;

    const scaleLeftX = p.scaleX - 28;
    const scaleRightX = p.scaleX + p.scaleW + 12;

    const maskLeftX = p.maskX - 28;
    const maskRightX = p.maskX + p.maskW + 12;

    const softmaxLeftX = p.softmaxX - 28;
    const softmaxRightX = p.softmaxX + p.softmaxW + 12;

    const zLeftX = p.zX - 28;
    const zRightX = p.zX + p.zW + 12;

    const x1LeftX = p.x1X - 28;

    const vBusX = zLeftX - 80;

    svg.setAttribute("viewBox", `0 0 ${p.canvasWidth} ${p.canvasHeight}`);

    svg.innerHTML = `
        <defs>
            <marker id="arrowHeadTf" markerWidth="10" markerHeight="10" refX="8" refY="5" orient="auto" markerUnits="userSpaceOnUse">
                <path d="M1,1 L9,5 L1,9" fill="none" stroke="rgba(56, 189, 248, 0.9)" stroke-width="2.2"></path>
            </marker>
        </defs>

        <!-- X_norm -> Q/K/V -->
        <line class="arrow-line"
            x1="${xNormRightX}"
            y1="${xNormCenterY}"
            x2="${qLeftX}"
            y2="${qCenterY}"
            marker-end="url(#arrowHeadTf)">
        </line>

        <line class="arrow-line"
            x1="${xNormRightX}"
            y1="${xNormCenterY}"
            x2="${kLeftX}"
            y2="${kCenterY}"
            marker-end="url(#arrowHeadTf)">
        </line>

        <line class="arrow-line"
            x1="${xNormRightX}"
            y1="${xNormCenterY}"
            x2="${vLeftX}"
            y2="${vCenterY}"
            marker-end="url(#arrowHeadTf)">
        </line>

        <!-- Q + K -> scores -->
        <line class="arrow-line"
            x1="${qRightX}"
            y1="${qCenterY}"
            x2="${scoresLeftX}"
            y2="${scoresCenterY}"
            marker-end="url(#arrowHeadTf)">
        </line>

        <line class="arrow-line"
            x1="${kRightX}"
            y1="${kCenterY}"
            x2="${scoresLeftX}"
            y2="${scoresCenterY}"
            marker-end="url(#arrowHeadTf)">
        </line>

        <!-- scores -> scaling -> mask -> softmax -->
        <line class="arrow-line"
            x1="${scoresRightX}"
            y1="${scoresCenterY}"
            x2="${scaleLeftX}"
            y2="${scaleCenterY}"
            marker-end="url(#arrowHeadTf)">
        </line>

        <line class="arrow-line"
            x1="${scaleRightX}"
            y1="${scaleCenterY}"
            x2="${maskLeftX}"
            y2="${maskCenterY}"
            marker-end="url(#arrowHeadTf)">
        </line>

        <line class="arrow-line"
            x1="${maskRightX}"
            y1="${maskCenterY}"
            x2="${softmaxLeftX}"
            y2="${softmaxCenterY}"
            marker-end="url(#arrowHeadTf)">
        </line>

        <!-- softmax -> Z -->
        <line class="arrow-line"
            x1="${softmaxRightX}"
            y1="${softmaxCenterY}"
            x2="${zLeftX}"
            y2="${zCenterY}"
            marker-end="url(#arrowHeadTf)">
        </line>

        <!-- V -> Z -->
        <path class="arrow-line"
            d="M ${vRightX} ${vCenterY} L ${vBusX} ${vCenterY} L ${vBusX} ${zCenterY} L ${zLeftX} ${zCenterY}"
            marker-end="url(#arrowHeadTf)">
        </path>

        <!-- Z -> X1 -->
        <line class="arrow-line"
            x1="${zRightX}"
            y1="${zCenterY}"
            x2="${x1LeftX}"
            y2="${x1CenterY}"
            marker-end="url(#arrowHeadTf)">
        </line>
    `;
}

function escapeHtml(value) {
    return String(value)
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;")
        .replaceAll("'", "&#039;");
}

function ensureCrossStageArrowLayer() {
    let svg = visualArea.querySelector(".cross-stage-arrows");

    if (!svg) {
        svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
        svg.classList.add("cross-stage-arrows");
        visualArea.appendChild(svg);
    }

    return svg;
}

function getRectInsideVisualArea(element) {
    const areaRect = visualArea.getBoundingClientRect();
    const rect = element.getBoundingClientRect();

    return {
        left: (rect.left - areaRect.left) / zoom,
        right: (rect.right - areaRect.left) / zoom,
        top: (rect.top - areaRect.top) / zoom,
        bottom: (rect.bottom - areaRect.top) / zoom,
        width: rect.width / zoom,
        height: rect.height / zoom
    };
}

function drawCrossStageArrows() {
    const node33 = visualArea.querySelector(".node-emb33");
    const node410 = visualArea.querySelector(".node-x1");
    const node55 = visualArea.querySelector(".node-ff-x2");

    if (!node33 || !node410 || !node55) {
        return;
    }

    const svg = ensureCrossStageArrowLayer();
    const areaRect = visualArea.getBoundingClientRect();

    const svgWidth = areaRect.width / zoom;
    const svgHeight = areaRect.height / zoom;

    const r33 = getRectInsideVisualArea(node33);
    const r410 = getRectInsideVisualArea(node410);
    const r55 = getRectInsideVisualArea(node55);


    const sharedBottomOffset = 530;

    const endOffsetToLeftForX1 = 29;
    const endOffsetToLeftForX2 = 29;

    const bendOffsetForX1 = 90;
    const bendOffsetForX2 = 90;

    const sharedRouteY = Math.max(r33.bottom, r410.bottom, r55.bottom) + sharedBottomOffset;

    const start1X = r33.left + r33.width / 2;
    const start1Y = r33.bottom;

    const target1X = r410.left;
    const end1X = target1X - endOffsetToLeftForX1;
    const end1Y = r410.top + r410.height / 2;

    const bend1X = target1X - bendOffsetForX1;

    const path1 = `
        M ${start1X} ${start1Y}
        L ${start1X} ${sharedRouteY}
        L ${bend1X} ${sharedRouteY}
        L ${bend1X} ${end1Y}
        L ${end1X} ${end1Y}
    `;

    const start2X = r410.left + r410.width / 2;
    const start2Y = r410.bottom;

    const target2X = r55.left;
    const end2X = target2X - endOffsetToLeftForX2;
    const end2Y = r55.top + r55.height / 2;

    const bend2X = target2X - bendOffsetForX2;

    const path2 = `
        M ${start2X} ${start2Y}
        L ${start2X} ${sharedRouteY}
        L ${bend2X} ${sharedRouteY}
        L ${bend2X} ${end2Y}
        L ${end2X} ${end2Y}
    `;

    svg.setAttribute("viewBox", `0 0 ${svgWidth} ${svgHeight}`);
    svg.innerHTML = `
        <path class="cross-arrow-line" d="${path1}"></path>
        <path class="cross-arrow-line" d="${path2}"></path>
    `;
}

window.addEventListener("resize", function () {
    requestAnimationFrame(function () {
        drawCrossStageArrows();
    });
});