import test from "node:test";
import assert from "node:assert/strict";
import {
  buildHistorySnapshot,
  normalizeDatabaseHistoryRecord,
  upsertDatabaseHistoryRecord
} from "./history.js";

const probabilities = [
  { class_name: "Plastic", probability: 0.05, percentage: 5 },
  { class_name: "Paper", probability: 0.10, percentage: 10 },
  { class_name: "Metal", probability: 0.75, percentage: 75 },
  { class_name: "Glass", probability: 0.05, percentage: 5 },
  { class_name: "Organic", probability: 0.05, percentage: 5 }
];

function dbRecord(id, date = "2026-12-20T10:00:00.000Z", filename = "metal.jpg") {
  return {
    id, filename, predictedClass: "Metal", confidence: 75,
    inferenceTime: 42.5, probabilities, date
  };
}

test("normalizes a valid Neon history row", () => {
  const item = normalizeDatabaseHistoryRecord(dbRecord(12));
  assert.ok(item);
  assert.equal(item.id, "db-12");
  assert.equal(item.recordId, "12");
  assert.equal(item.predictedClass, "Metal");
  assert.equal(item.legacyLocal, false);
  assert.equal(item.probabilities.length, 5);
});

test("rejects malformed records and unknown classes", () => {
  assert.equal(normalizeDatabaseHistoryRecord(null), null);
  assert.equal(normalizeDatabaseHistoryRecord({
    ...dbRecord(13), predictedClass: "Unknown"
  }), null);
  assert.equal(normalizeDatabaseHistoryRecord({
    ...dbRecord(14), probabilities: []
  }), null);
});

test("database rows replace cached copies while legacy rows remain archived", () => {
  const cached = [
    {
      id: "db-cache-12", recordId: 12, filename: "cached-copy.jpg",
      predictedClass: "Metal", confidence: 75, inferenceTime: 42.5,
      probabilities, date: "2026-12-20T10:00:00.000Z"
    },
    {
      id: "old-cnn-v2", recordId: null, filename: "old-browser-record.jpg",
      predictedClass: "Paper", confidence: 88, inferenceTime: 15,
      probabilities: [], date: "2026-12-19T10:00:00.000Z"
    }
  ];
  const snapshot = buildHistorySnapshot([dbRecord(12)], cached, 100);
  assert.equal(snapshot.length, 2);
  assert.equal(snapshot[0].recordId, "12");
  assert.equal(snapshot[0].filename, "metal.jpg");
  assert.equal(snapshot[0].legacyLocal, false);
  assert.equal(snapshot[1].legacyLocal, true);
  assert.equal(snapshot[1].filename, "old-browser-record.jpg");
});

test("sorts newest first and enforces history limit", () => {
  const snapshot = buildHistorySnapshot([
    dbRecord(1, "2026-12-18T10:00:00.000Z"),
    dbRecord(2, "2026-12-20T10:00:00.000Z"),
    dbRecord(3, "2026-12-19T10:00:00.000Z")
  ], [], 2);
  assert.equal(snapshot.length, 2);
  assert.deepEqual(snapshot.map(item => item.recordId), ["2", "3"]);
});

test("upserts by database ID instead of appending a duplicate", () => {
  const oldCopy = {
    ...normalizeDatabaseHistoryRecord(dbRecord(12)),
    filename: "stale-cache.jpg"
  };
  const freshCopy = {
    ...normalizeDatabaseHistoryRecord(dbRecord(12)),
    filename: "fresh-server.jpg",
    date: "2026-12-20T11:00:00.000Z"
  };
  const updated = upsertDatabaseHistoryRecord([oldCopy], freshCopy, 100);
  assert.equal(updated.length, 1);
  assert.equal(updated[0].recordId, "12");
  assert.equal(updated[0].filename, "fresh-server.jpg");
});
