import * as ort from "onnxruntime-web/wasm";

const CLASS_NAMES = [
  "Plastic",
  "Paper",
  "Metal",
  "Glass",
  "Organic"
];

const IMAGE_SIZE = 224;

let sessionPromise = null;

function assetURL(relativePath) {
  const basePath = import.meta.env.BASE_URL || "/";
  return new URL(
    `${basePath}${relativePath}`,
    window.location.origin
  ).href;
}

// ------------------------------------------------------------
// Initialize one reusable ONNX Runtime session
// ------------------------------------------------------------
export async function initializeClassifier() {
  if (!sessionPromise) {
    sessionPromise = (async () => {
      // GitHub Pages does not provide cross-origin isolation
      // by default, so use single-threaded WASM CPU inference.
      ort.env.wasm.numThreads = 1;
      ort.env.logLevel = "error";

      ort.env.wasm.wasmPaths = {
        wasm: assetURL(
          "ort/ort-wasm-simd-threaded.wasm"
        ),
        mjs: assetURL(
          "ort/ort-wasm-simd-threaded.mjs"
        )
      };

      const modelURL = assetURL(
        "models/cnn_v2.onnx"
      );

      const session = await ort.InferenceSession.create(
        modelURL,
        {
          executionProviders: ["wasm"],
          graphOptimizationLevel: "all"
        }
      );

      if (
        session.inputNames.length !== 1 ||
        session.outputNames.length !== 1
      ) {
        throw new Error(
          "Unexpected ONNX model input/output configuration."
        );
      }

      return session;
    })().catch((error) => {
      sessionPromise = null;
      throw error;
    });
  }

  return sessionPromise;
}

// ------------------------------------------------------------
// Convert image to RGB float32 NCHW tensor.
// Matches the original backend's:
// Resize((224, 224)) -> ToTensor()
// ------------------------------------------------------------
async function imageToTensor(file) {
  if (!(file instanceof Blob)) {
    throw new TypeError("Input must be an image file.");
  }

  if (typeof createImageBitmap !== "function") {
    throw new Error(
      "This browser does not support createImageBitmap."
    );
  }

  // Disable automatic EXIF orientation to remain closer
  // to the original PIL Image.convert("RGB") behavior.
  const bitmap = await createImageBitmap(
    file,
    { imageOrientation: "none" }
  );

  try {
    const canvas = document.createElement("canvas");
    canvas.width = IMAGE_SIZE;
    canvas.height = IMAGE_SIZE;

    const context = canvas.getContext("2d", {
      willReadFrequently: true,
      colorSpace: "srgb"
    });

    if (!context) {
      throw new Error(
        "Unable to initialize the image processing canvas."
      );
    }

    context.imageSmoothingEnabled = true;
    context.imageSmoothingQuality = "high";

    // Direct resize to 224x224, matching the original
    // fixed-size torchvision Resize transformation.
    context.drawImage(
      bitmap,
      0,
      0,
      IMAGE_SIZE,
      IMAGE_SIZE
    );

    const imageData = context.getImageData(
      0,
      0,
      IMAGE_SIZE,
      IMAGE_SIZE
    ).data;

    const planeSize = IMAGE_SIZE * IMAGE_SIZE;

    // ONNX input: [1, 3, 224, 224]
    const tensorData = new Float32Array(
      3 * planeSize
    );

    for (let pixel = 0; pixel < planeSize; pixel += 1) {
      const rgbaOffset = pixel * 4;

      tensorData[pixel] =
        imageData[rgbaOffset] / 255;

      tensorData[planeSize + pixel] =
        imageData[rgbaOffset + 1] / 255;

      tensorData[2 * planeSize + pixel] =
        imageData[rgbaOffset + 2] / 255;
    }

    return {
      tensor: new ort.Tensor(
        "float32",
        tensorData,
        [1, 3, IMAGE_SIZE, IMAGE_SIZE]
      ),
      originalWidth: bitmap.width,
      originalHeight: bitmap.height
    };

  } finally {
    bitmap.close();
  }
}

// ------------------------------------------------------------
// Softmax with numerical stability
// ------------------------------------------------------------
function calculateProbabilities(logits) {
  if (
    !logits ||
    logits.length !== CLASS_NAMES.length
  ) {
    throw new Error(
      "CNN returned an unexpected number of output values."
    );
  }

  const values = Array.from(logits);

  if (!values.every(Number.isFinite)) {
    throw new Error(
      "CNN returned invalid numerical output."
    );
  }

  const maximum = Math.max(...values);

  const exponentials = values.map(
    value => Math.exp(value - maximum)
  );

  const denominator = exponentials.reduce(
    (sum, value) => sum + value,
    0
  );

  if (!Number.isFinite(denominator) || denominator <= 0) {
    throw new Error(
      "Unable to calculate the prediction probabilities."
    );
  }

  return exponentials.map(
    value => value / denominator
  );
}

// ------------------------------------------------------------
// Browser-side prediction
// ------------------------------------------------------------
export async function predictImage(file) {
  const startedAt = performance.now();

  const session = await initializeClassifier();

  const prepared = await imageToTensor(file);

  const inputName = session.inputNames[0];
  const outputName = session.outputNames[0];

  const outputs = await session.run({
    [inputName]: prepared.tensor
  });

  const logits = outputs[outputName]?.data;

  if (!logits) {
    throw new Error(
      "The ONNX model did not return prediction logits."
    );
  }

  const probabilities = calculateProbabilities(
    logits
  );

  let predictedIndex = 0;

  for (
    let index = 1;
    index < probabilities.length;
    index += 1
  ) {
    if (
      probabilities[index] >
      probabilities[predictedIndex]
    ) {
      predictedIndex = index;
    }
  }

  const probabilityRecords = probabilities
    .map((probability, index) => ({
      class_name: CLASS_NAMES[index],
      probability,
      percentage: probability * 100
    }))
    .sort(
      (a, b) => b.probability - a.probability
    );

  const confidence = probabilities[predictedIndex];

  return {
    model: "CNN Augmentation V2",
    predicted_class: CLASS_NAMES[predictedIndex],
    confidence,
    confidence_percent: confidence * 100,
    probabilities: probabilityRecords,
    inference_time_ms: performance.now() - startedAt,
    image_width: prepared.originalWidth,
    image_height: prepared.originalHeight,
    device: "WASM CPU"
  };
}
