const MATERIAL_CLASSES = ["Plastic", "Paper", "Metal", "Glass", "Organic"];
const MATERIAL_CLASS_SET = new Set(MATERIAL_CLASSES);

function isFiniteNumber(value) {
  return typeof value === "number" && Number.isFinite(value);
}

export function normalizeDatabaseHistoryRecord(record) {
  if (!record || typeof record !== "object") return null;
  const numericId = Number(record.id);
  const confidence = Number(record.confidence);
  const inferenceTime = Number(record.inferenceTime);
  const date = record.date;

  if (
    !Number.isSafeInteger(numericId) || numericId <= 0 ||
    typeof record.filename !== "string" || !record.filename.trim() ||
    !MATERIAL_CLASS_SET.has(record.predictedClass) ||
    !isFiniteNumber(confidence) || confidence < 0 || confidence > 100 ||
    !isFiniteNumber(inferenceTime) || inferenceTime < 0 ||
    typeof date !== "string" || !Number.isFinite(Date.parse(date)) ||
    !Array.isArray(record.probabilities) ||
    record.probabilities.length !== MATERIAL_CLASSES.length
  ) return null;

  const probabilities = record.probabilities.map(item => {
    if (
      !item || !MATERIAL_CLASS_SET.has(item.class_name) ||
      !isFiniteNumber(item.probability) || item.probability < 0 || item.probability > 1 ||
      !isFiniteNumber(item.percentage) || item.percentage < 0 || item.percentage > 100
    ) return null;
    return {
      class_name: item.class_name,
      probability: item.probability,
      percentage: item.percentage
    };
  });
  if (probabilities.some(item => item === null)) return null;

  const names = new Set(probabilities.map(item => item.class_name));
  if (
    names.size !== MATERIAL_CLASSES.length ||
    MATERIAL_CLASSES.some(name => !names.has(name))
  ) return null;

  const sum = probabilities.reduce((total, item) => total + item.probability, 0);
  if (Math.abs(sum - 1) > 0.002) return null;

  return {
    id: `db-${numericId}`,
    recordId: String(numericId),
    legacyLocal: false,
    filename: record.filename,
    predictedClass: record.predictedClass,
    confidence,
    inferenceTime,
    probabilities,
    date
  };
}

export function buildHistorySnapshot(databaseRecords, cachedHistory = [], limit = 1000) {
  if (!Array.isArray(databaseRecords) || !Array.isArray(cachedHistory)) {
    throw new TypeError("History inputs must be arrays.");
  }
  if (!Number.isSafeInteger(limit) || limit < 1) {
    throw new RangeError("History limit must be a positive safe integer.");
  }

  const databaseById = new Map();
  for (const rawRecord of databaseRecords) {
    const normalized = normalizeDatabaseHistoryRecord(rawRecord);
    if (!normalized) throw new Error("A database history record failed validation.");
    databaseById.set(normalized.recordId, normalized);
  }

  // Preserve cached database records absent from this response as well.
  // This protects a prediction created while the initial history request
  // was in flight; the next reload will reconcile it against Neon.
  for (const cached of cachedHistory) {
    if (!cached || cached.recordId == null) continue;
    const cachedId = String(cached.recordId);
    if (databaseById.has(cachedId)) continue;

    const normalizedCached = normalizeDatabaseHistoryRecord({
      id: cachedId,
      filename: cached.filename,
      predictedClass: cached.predictedClass,
      confidence: cached.confidence,
      inferenceTime: cached.inferenceTime,
      probabilities: cached.probabilities,
      date: cached.date
    });

    if (normalizedCached) {
      databaseById.set(cachedId, normalizedCached);
    }
  }

  const legacyRecords = cachedHistory
    .filter(item => item && item.recordId == null)
    .map((item, index) => ({
      ...item,
      id: String(item.id || `legacy-${index + 1}`),
      recordId: null,
      legacyLocal: true
    }));

  return [...databaseById.values(), ...legacyRecords]
    .sort((left, right) => Date.parse(right.date) - Date.parse(left.date))
    .slice(0, limit);
}

export function upsertDatabaseHistoryRecord(currentHistory, entry, limit = 1000) {
  if (!Array.isArray(currentHistory) || !entry || entry.recordId == null) {
    throw new TypeError("A valid history array and database record are required.");
  }
  const recordId = String(entry.recordId);
  return [
    { ...entry, id: `db-${recordId}`, recordId, legacyLocal: false },
    ...currentHistory.filter(item => String(item.recordId ?? "") !== recordId)
  ]
    .sort((left, right) => Date.parse(right.date) - Date.parse(left.date))
    .slice(0, limit);
}
