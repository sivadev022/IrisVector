const API_BASE_URL = "http://127.0.0.1:8000";

const menuToggle = document.querySelector(".menu-toggle");
const mobileMenu = document.querySelector(".mobile-menu");

menuToggle?.addEventListener("click", () => {
  if (!mobileMenu) return;

  const open = mobileMenu.classList.toggle("open");

  menuToggle.setAttribute("aria-expanded", String(open));
  mobileMenu.setAttribute("aria-hidden", String(!open));
});

document.querySelectorAll(".mobile-menu a").forEach((link) => {
  link.addEventListener("click", () => {
    mobileMenu?.classList.remove("open");
    menuToggle?.setAttribute("aria-expanded", "false");
    mobileMenu?.setAttribute("aria-hidden", "true");
  });
});

document.querySelectorAll('a[href^="#"]').forEach((link) => {
  link.addEventListener("click", (event) => {
    const href = link.getAttribute("href");

    if (!href || href === "#") return;

    let target = null;

    try {
      target = document.querySelector(href);
    } catch {
      return;
    }

    if (!target) return;

    event.preventDefault();

    const offset = 72;

    window.scrollTo({
      top: target.getBoundingClientRect().top + window.scrollY - offset,
      behavior: "smooth"
    });
  });
});

const revealTargets = document.querySelectorAll(
  ".intro-grid, .editorial-image, .editorial-copy, .condition-card, .steps article, .assessment-grid, .about-image, .about-copy"
);

revealTargets.forEach((element) => {
  element.classList.add("reveal");
});

if ("IntersectionObserver" in window) {
  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          entry.target.classList.add("visible");
          observer.unobserve(entry.target);
        }
      });
    },
    {
      threshold: 0.12
    }
  );

  revealTargets.forEach((element) => {
    observer.observe(element);
  });
} else {
  revealTargets.forEach((element) => {
    element.classList.add("visible");
  });
}

const form = document.querySelector("#assessmentForm");
const status = document.querySelector("#formStatus");
const conditionSelect = document.querySelector("#conditionSelect");
const nameInput = document.querySelector("#nameInput");
const ageInput = document.querySelector("#ageInput");
const nameError = document.querySelector("#nameError");
const ageError = document.querySelector("#ageError");
const resetButton = document.querySelector("#resetAssessment");
const inputCount = document.querySelector("#inputCount");

let conditionDefinitions = {};
let fieldsContainer = null;
let resultContainer = null;
let apiAvailable = false;

function createAssessmentUI() {
  if (!form || !conditionSelect) return;

  fieldsContainer = document.querySelector("#dynamicFields");

  if (!fieldsContainer) {
    fieldsContainer = document.createElement("div");
    fieldsContainer.id = "dynamicFields";
    fieldsContainer.className = "dynamic-fields";

    const nameLabel = document
      .querySelector("#nameInput")
      ?.closest("label");

    if (nameLabel) {
      nameLabel.insertAdjacentElement(
        "afterend",
        fieldsContainer
      );
    } else {
      form.prepend(fieldsContainer);
    }
  }

  resultContainer = document.querySelector("#predictionResult");

  if (!resultContainer) {
    resultContainer = document.createElement("div");
    resultContainer.id = "predictionResult";
    resultContainer.className = "prediction-result";
    resultContainer.setAttribute("aria-live", "polite");

    const submitButton = form.querySelector(
      "button[type='submit']"
    );

    if (submitButton) {
      submitButton.insertAdjacentElement(
        "afterend",
        resultContainer
      );
    } else {
      form.appendChild(resultContainer);
    }
  }
}

function setFieldError(input, errorElement, message) {
  if (errorElement) {
    errorElement.textContent = message || "";
  }

  if (input) {
    input.setAttribute(
      "aria-invalid",
      message ? "true" : "false"
    );
  }
}

function clearAssessmentFieldErrors() {
  setFieldError(nameInput, nameError, "");
  setFieldError(ageInput, ageError, "");
}

function validateNameField() {
  const value = nameInput?.value.trim() || "";

  if (!value) {
    setFieldError(
      nameInput,
      nameError,
      "Please enter your full name."
    );

    return false;
  }

  setFieldError(nameInput, nameError, "");

  return true;
}

function validateAgeField() {
  const rawValue = ageInput?.value.trim() || "";

  if (!rawValue) {
    setFieldError(
      ageInput,
      ageError,
      "Please enter your age."
    );

    return false;
  }

  const value = Number(rawValue);

  if (
    !Number.isFinite(value) ||
    value < 1 ||
    value > 120 ||
    !Number.isInteger(value)
  ) {
    setFieldError(
      ageInput,
      ageError,
      "Age must be a whole number between 1 and 120."
    );

    return false;
  }

  setFieldError(ageInput, ageError, "");

  return true;
}

function getFieldsForCondition(condition) {
  const fields = conditionDefinitions[condition];

  if (!Array.isArray(fields)) {
    return [];
  }

  return fields;
}

function renderFields(condition) {
  if (!fieldsContainer) return;

  const fields = getFieldsForCondition(condition);

  fieldsContainer.innerHTML = "";

  if (inputCount) {
    inputCount.textContent = fields.length
      ? `${fields.length} field${fields.length === 1 ? "" : "s"}`
      : "—";
  }

  if (!fields.length) {
    fieldsContainer.innerHTML = `
      <div class="form-status error">
        Unable to load the input fields for ${escapeHTML(condition)}.
      </div>
    `;

    return;
  }

  const heading = document.createElement("div");

  heading.className = "dynamic-fields-heading";

  heading.innerHTML = `
    <span>Clinical inputs</span>
    <small>${fields.length} required values</small>
  `;

  fieldsContainer.appendChild(heading);

  const grid = document.createElement("div");

  grid.className = "dynamic-fields-grid";

  fields.forEach((field) => {
    const key = field.key;
    const label = field.label || key;
    const type = field.type || "number";

    const wrapper = document.createElement("label");

    wrapper.className = "dynamic-field";

    const labelText = document.createElement("span");

    labelText.textContent = label;

    wrapper.appendChild(labelText);

    let input;

    if (type === "select") {
      input = document.createElement("select");

      input.name = key;
      input.id = createFieldId(key);
      input.required = true;

      if (Array.isArray(field.options)) {
        field.options.forEach((option) => {
          const optionElement = document.createElement("option");

          optionElement.value = String(option.value);
          optionElement.textContent = option.label;

          if (
            field.default !== undefined &&
            String(field.default) === String(option.value)
          ) {
            optionElement.selected = true;
          }

          input.appendChild(optionElement);
        });
      }
    } else {
      input = document.createElement("input");

      input.type =
        type === "integer" || type === "number"
          ? "number"
          : "text";

      input.name = key;
      input.id = createFieldId(key);
      input.required = true;
      input.autocomplete = "off";

      if (field.min !== undefined) {
        input.min = String(field.min);
      }

      if (field.max !== undefined) {
        input.max = String(field.max);
      }

      if (field.step !== undefined) {
        input.step = String(field.step);
      } else if (type === "number") {
        input.step = "any";
      } else if (type === "integer") {
        input.step = "1";
      }

      if (field.default !== undefined) {
        input.value = String(field.default);
      }
    }

    wrapper.appendChild(input);

    if (field.unit) {
      const unit = document.createElement("small");

      unit.className = "field-unit";
      unit.textContent = field.unit;

      wrapper.appendChild(unit);
    }

    grid.appendChild(wrapper);
  });

  fieldsContainer.appendChild(grid);
}

function createFieldId(key) {
  return `field-${String(key)
    .replace(/[^a-zA-Z0-9_-]/g, "-")
    .replace(/-+/g, "-")
    .replace(/^-|-$/g, "")}`;
}

function findFieldInput(key) {
  const id = createFieldId(key);

  return document.getElementById(id);
}

async function checkAPI() {
  try {
    const response = await fetch(
      `${API_BASE_URL}/api/health`,
      {
        method: "GET",
        headers: {
          Accept: "application/json"
        }
      }
    );

    if (!response.ok) {
      throw new Error("API unavailable");
    }

    const data = await response.json();

    apiAvailable = data?.status === "ok";

    updateAPIStatus();

    return apiAvailable;
  } catch {
    apiAvailable = false;

    updateAPIStatus();

    return false;
  }
}

function updateAPIStatus() {
  let indicator = document.querySelector("#apiStatus");

  if (!indicator) {
    indicator = document.createElement("div");

    indicator.id = "apiStatus";
    indicator.className = "api-status";

    document.body.appendChild(indicator);
  }

  indicator.classList.toggle("online", apiAvailable);

  indicator.textContent = apiAvailable
    ? "IrisVector API connected"
    : "IrisVector API offline";
}

async function loadConditions() {
  try {
    const response = await fetch(
      `${API_BASE_URL}/api/conditions`,
      {
        method: "GET",
        headers: {
          Accept: "application/json"
        }
      }
    );

    if (!response.ok) {
      throw new Error("Could not load conditions.");
    }

    const data = await response.json();

    if (!Array.isArray(data.conditions)) {
      throw new Error("Invalid conditions response.");
    }

    const definitions = {};

    data.conditions.forEach((condition) => {
      if (
        condition.name &&
        Array.isArray(condition.fields)
      ) {
        definitions[condition.name] = condition.fields;
      }
    });

    if (!Object.keys(definitions).length) {
      throw new Error("No conditions returned by API.");
    }

    conditionDefinitions = definitions;

    updateConditionSelect(data.conditions);

    renderFields(
      conditionSelect?.value || data.conditions[0].name
    );
  } catch (error) {
    console.error(
      "Failed to load conditions:",
      error
    );

    conditionDefinitions = {};

    if (fieldsContainer) {
      fieldsContainer.innerHTML = `
        <div class="form-status error">
          Unable to load assessment fields from the IrisVector API.
          Please make sure FastAPI is running.
        </div>
      `;
    }
  }
}

function updateConditionSelect(conditions) {
  if (!conditionSelect) return;

  const currentValue = conditionSelect.value;

  conditionSelect.innerHTML = "";

  conditions.forEach((condition) => {
    const option = document.createElement("option");

    option.value = condition.name;
    option.textContent = condition.name;

    if (condition.name === currentValue) {
      option.selected = true;
    }

    conditionSelect.appendChild(option);
  });

  if (!conditionSelect.value && conditions.length) {
    conditionSelect.value = conditions[0].name;
  }
}

function collectPredictionData(condition) {
  const fields = getFieldsForCondition(condition);

  if (!fields.length) {
    throw new Error(
      `No fields are available for ${condition}.`
    );
  }

  const features = {};

  for (const field of fields) {
    const key = field.key;
    const label = field.label || key;
    const type = field.type || "number";

    const input = findFieldInput(key);

    if (!input) {
      throw new Error(`Missing field: ${label}.`);
    }

    const rawValue = input.value.trim();

    if (!rawValue) {
      throw new Error(`Please enter ${label}.`);
    }

    if (type === "integer") {
      const value = Number(rawValue);

      if (!Number.isInteger(value)) {
        throw new Error(
          `${label} must be a whole number.`
        );
      }

      if (
        field.min !== undefined &&
        value < Number(field.min)
      ) {
        throw new Error(
          `${label} must be at least ${field.min}.`
        );
      }

      if (
        field.max !== undefined &&
        value > Number(field.max)
      ) {
        throw new Error(
          `${label} must be at most ${field.max}.`
        );
      }

      features[key] = value;
      continue;
    }

    if (type === "number") {
      const value = Number(rawValue);

      if (!Number.isFinite(value)) {
        throw new Error(
          `${label} must be a valid number.`
        );
      }

      if (
        field.min !== undefined &&
        value < Number(field.min)
      ) {
        throw new Error(
          `${label} must be at least ${field.min}.`
        );
      }

      if (
        field.max !== undefined &&
        value > Number(field.max)
      ) {
        throw new Error(
          `${label} must be at most ${field.max}.`
        );
      }

      features[key] = value;
      continue;
    }

    features[key] = rawValue;
  }

  return features;
}

function showStatus(message, type = "") {
  if (!status) return;

  status.textContent = message;

  status.classList.remove(
    "success",
    "error",
    "loading"
  );

  if (type) {
    status.classList.add(type);
  }
}

function showResult(result) {
  if (!resultContainer) return;

  const prediction =
    result?.prediction ??
    result?.result ??
    result?.label ??
    result?.predicted_class ??
    result?.prediction_label;

  const probability =
    result?.probability ??
    result?.confidence ??
    result?.prediction_probability ??
    result?.risk_probability;

  const probabilityText = formatProbability(
    probability
  );

  const positive =
    result?.positive ??
    result?.risk ??
    result?.is_positive ??
    result?.has_disease ??
    isPositivePrediction(prediction);

  const model =
    result?.model ??
    result?.model_name ??
    "IrisVector ML model";

  resultContainer.classList.add("visible");

  resultContainer.innerHTML = `
    <div class="result-header">
      <span class="result-kicker">
        IRISVECTOR RESULT
      </span>

      <span class="result-indicator ${
        positive ? "positive" : "negative"
      }">
        ${
          positive
            ? "Signal detected"
            : "No signal detected"
        }
      </span>
    </div>

    <div class="result-main">
      <div>
        <small>Prediction</small>
        <strong>
          ${escapeHTML(
            formatPrediction(prediction)
          )}
        </strong>
      </div>

      <div>
        <small>Probability</small>
        <strong>
          ${escapeHTML(probabilityText)}
        </strong>
      </div>

      <div>
        <small>Model</small>
        <strong>
          ${escapeHTML(model)}
        </strong>
      </div>
    </div>

    <p class="result-note">
      This machine-learning result is for educational and
      informational purposes only. It is not a medical diagnosis.
      Please consult a qualified healthcare professional for
      medical interpretation.
    </p>
  `;

  resultContainer.scrollIntoView({
    behavior: "smooth",
    block: "nearest"
  });
}

function formatProbability(value) {
  if (
    value === undefined ||
    value === null ||
    value === ""
  ) {
    return "—";
  }

  const numericValue = Number(value);

  if (!Number.isFinite(numericValue)) {
    return String(value);
  }

  const percentage =
    numericValue <= 1
      ? numericValue * 100
      : numericValue;

  return `${percentage.toFixed(1)}%`;
}

function isPositivePrediction(value) {
  if (value === undefined || value === null) {
    return false;
  }

  if (typeof value === "number") {
    return value === 1;
  }

  const normalized = String(value)
    .trim()
    .toLowerCase();

  return [
    "1",
    "true",
    "positive",
    "disease",
    "high risk",
    "at risk",
    "yes",
    "malignant"
  ].includes(normalized);
}

function formatPrediction(value) {
  if (value === undefined || value === null) {
    return "Unavailable";
  }

  if (typeof value === "number") {
    return value === 1
      ? "Positive"
      : "Negative";
  }

  const normalized = String(value)
    .trim()
    .toLowerCase();

  if (
    [
      "1",
      "true",
      "positive",
      "disease",
      "high risk",
      "at risk",
      "yes",
      "malignant"
    ].includes(normalized)
  ) {
    return "Positive";
  }

  if (
    [
      "0",
      "false",
      "negative",
      "no disease",
      "low risk",
      "not at risk",
      "no",
      "benign"
    ].includes(normalized)
  ) {
    return "Negative";
  }

  return String(value);
}

function escapeHTML(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

async function submitPrediction(event) {
  event.preventDefault();

  if (!form || !conditionSelect) return;

  clearAssessmentFieldErrors();

  const condition =
    conditionSelect.value;

  const nameValid = validateNameField();
  const ageValid = validateAgeField();

  if (!nameValid || !ageValid) {
    showStatus(
      "Please fix the highlighted fields and try again.",
      "error"
    );

    if (!nameValid) {
      nameInput?.focus();
    } else {
      ageInput?.focus();
    }

    return;
  }

  const name =
    nameInput?.value.trim() || "";

  let features;

  try {
    features =
      collectPredictionData(condition);
  } catch (error) {
    showStatus(
      error.message ||
        "Please check your assessment inputs.",
      "error"
    );

    return;
  }

  if (!apiAvailable) {
    const available =
      await checkAPI();

    if (!available) {
      showStatus(
        "The IrisVector API is not running. Start FastAPI on port 8000 and try again.",
        "error"
      );

      return;
    }
  }

  const submitButton =
    form.querySelector(
      "button[type='submit']"
    );

  let originalButtonHTML =
    "Continue to assessment <span>→</span>";

  if (submitButton) {
    originalButtonHTML =
      submitButton.innerHTML;

    submitButton.disabled = true;
    submitButton.classList.add("loading");

    submitButton.innerHTML =
      "Analyzing <span>...</span>";
  }

  if (resultContainer) {
    resultContainer.classList.remove(
      "visible"
    );

    resultContainer.innerHTML = "";
  }

  showStatus(
    `Analyzing ${condition}. Please wait...`,
    "loading"
  );

  try {
    const response =
      await fetch(
        `${API_BASE_URL}/api/predict`,
        {
          method: "POST",

          headers: {
            "Content-Type":
              "application/json",
            Accept:
              "application/json"
          },

          body: JSON.stringify({
            name,
            condition,
            values: features
          })
        }
      );

    let data = {};

    try {
      data =
        await response.json();
    } catch {
      data = {};
    }

    if (!response.ok) {
      const detail =
        data?.detail ??
        data?.message ??
        data?.error ??
        "The prediction request failed.";

      if (Array.isArray(detail)) {
        throw new Error(
          detail
            .map(
              (item) =>
                item?.msg ||
                "Invalid input"
            )
            .join(", ")
        );
      }

      throw new Error(
        String(detail)
      );
    }

    showStatus(
      `${condition} assessment completed successfully.`,
      "success"
    );

    showResult(data);
  } catch (error) {
    console.error(
      "IrisVector prediction error:",
      error
    );

    showStatus(
      error?.message ||
        "Unable to connect to the IrisVector prediction service.",
      "error"
    );
  } finally {
    if (submitButton) {
      submitButton.disabled = false;
      submitButton.classList.remove(
        "loading"
      );

      submitButton.innerHTML =
        originalButtonHTML;
    }
  }
}

form?.addEventListener(
  "submit",
  submitPrediction
);

conditionSelect?.addEventListener(
  "change",
  () => {
    const condition =
      conditionSelect.value;

    renderFields(condition);

    if (resultContainer) {
      resultContainer.classList.remove(
        "visible"
      );

      resultContainer.innerHTML = "";
    }

    showStatus("");
  }
);

nameInput?.addEventListener("input", () => {
  setFieldError(nameInput, nameError, "");
});

ageInput?.addEventListener("input", () => {
  setFieldError(ageInput, ageError, "");
});

nameInput?.addEventListener("blur", validateNameField);
ageInput?.addEventListener("blur", validateAgeField);

resetButton?.addEventListener("click", () => {
  if (!form || !conditionSelect) return;

  form.reset();
  clearAssessmentFieldErrors();
  renderFields(conditionSelect.value || "Diabetes");

  if (resultContainer) {
    resultContainer.classList.remove("visible");
    resultContainer.innerHTML = "";
  }

  showStatus("");

  nameInput?.focus();
});

document
  .querySelectorAll(".condition-card")
  .forEach((card) => {
    const cardLink =
      card.querySelector(".card-link");

    cardLink?.addEventListener(
      "click",
      () => {
        const select =
          document.querySelector(
            "#conditionSelect"
          );

        if (!select) return;

        const condition =
          card.dataset.condition;

        if (
          condition &&
          conditionDefinitions[condition]
        ) {
          select.value =
            condition;

          renderFields(condition);
        }
      }
    );
  });

const header =
  document.querySelector(
    ".site-header"
  );

window.addEventListener(
  "scroll",
  () => {
    if (!header) return;

    header.classList.toggle(
      "scrolled",
      window.scrollY > 30
    );
  },
  {
    passive: true
  }
);

document.addEventListener(
  "DOMContentLoaded",
  async () => {
    createAssessmentUI();

    renderFields(
      conditionSelect?.value ||
        "Diabetes"
    );

    await checkAPI();

    if (apiAvailable) {
      await loadConditions();
    } else {
      showStatus(
        "Connect the IrisVector API to load the assessment fields.",
        "error"
      );
    }
  }
);
