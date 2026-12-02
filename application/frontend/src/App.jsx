
import { useEffect, useMemo, useRef, useState } from "react";

import {
  motion,
  AnimatePresence,
  LayoutGroup
} from "motion/react";

import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis
} from "recharts";

import {
  Recycle,
  UploadCloud,
  ScanLine,
  ImagePlus,
  Moon,
  Sun,
  Server,
  Activity,
  Zap,
  TrendingUp,
  BarChart3,
  Layers,
  Leaf,
  ShieldCheck,
  AlertCircle,
  CheckCircle2,
  Clock3,
  FileImage,
  RefreshCw,
  Trash2,
  Download,
  Filter,
  Sparkles,
  ArrowRight,
  X,
  Info
} from "lucide-react";

import "./index.css";


const CLASSES = [
  { name: "Plastic", color: "#22b98a" },
  { name: "Paper", color: "#d7a65d" },
  { name: "Metal", color: "#8398ae" },
  { name: "Glass", color: "#5c9ce0" },
  { name: "Organic", color: "#91b95e" }
];

const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || ""
).replace(/\/+$/, "");

const API = {
  health: `${API_BASE_URL}/api/health`,
  classes: `${API_BASE_URL}/api/classes`,
  predict: `${API_BASE_URL}/api/predict`,
  analyticsHistory: `${API_BASE_URL}/api/analytics/history`
};

const MAX_SIZE = 10 * 1024 * 1024;
const MAX_FUNCTION_PAYLOAD_BYTES = 4 * 1024 * 1024;
const HISTORY_LIMIT = 1000;
const HISTORY_STORAGE_KEY = "smart-recycling-history-v1";

const ALLOWED_TYPES = [
  "image/jpeg",
  "image/png",
  "image/webp"
];


function materialColor(name) {
  return CLASSES.find(item => item.name === name)?.color || "#8398ae";
}

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(2)} MB`;
}
// Compress an inference copy below Vercel's standard 4.5 MB request limit.
// The original image remains untouched for preview and filename display.
async function prepareServerlessUpload(file) {
  let bitmap;
  try {
    bitmap = await createImageBitmap(file);
  } catch {
    throw new Error("The selected image could not be decoded by this browser.");
  }

  try {
    if (bitmap.width * bitmap.height > 25_000_000) {
      throw new Error("The image dimensions exceed the 25-megapixel safety limit.");
    }

    const canvas = document.createElement("canvas");
    const context = canvas.getContext("2d", { alpha: false });
    if (!context) {
      throw new Error("Your browser could not prepare the image for upload.");
    }

    for (const maxEdge of [1600, 1280, 1024]) {
      const scale = Math.min(1, maxEdge / Math.max(bitmap.width, bitmap.height));
      canvas.width = Math.max(1, Math.round(bitmap.width * scale));
      canvas.height = Math.max(1, Math.round(bitmap.height * scale));
      context.fillStyle = "#ffffff";
      context.fillRect(0, 0, canvas.width, canvas.height);
      context.drawImage(bitmap, 0, 0, canvas.width, canvas.height);

      for (const quality of [0.90, 0.85, 0.80, 0.75, 0.70, 0.65]) {
        const blob = await new Promise(resolve => {
          canvas.toBlob(resolve, "image/jpeg", quality);
        });
        if (blob && blob.size <= MAX_FUNCTION_PAYLOAD_BYTES) {
          const baseName = file.name.replace(/\.[^.]+$/, "") || "recycling-image";
          return new File([blob], baseName + ".jpg", {
            type: "image/jpeg",
            lastModified: file.lastModified
          });
        }
      }
    }

    throw new Error("The image could not be compressed enough for the free hosting upload limit.");
  } finally {
    if (bitmap && typeof bitmap.close === "function") bitmap.close();
  }
}


function TooltipBox({ active, payload, mode = "percent" }) {
  if (!active || !payload?.length) return null;

  return (
    <div className="chart-tooltip">
      {payload.map((item, index) => (
        <div className="tooltip-line" key={index}>
          <span
            className="tooltip-dot"
            style={{ background: item.color || item.fill }}
          />
          <span>{item.name || item.dataKey}</span>
          <strong>
            {mode === "count"
              ? `${item.value} scans`
              : `${Number(item.value).toFixed(2)}%`}
          </strong>
        </div>
      ))}
    </div>
  );
}


function App() {

  const inputRef = useRef(null);

  const [theme, setTheme] = useState(
    () => localStorage.getItem("smart-recycling-theme") || "light"
  );

  const [view, setView] = useState("classifier");

  const [apiStatus, setApiStatus] = useState("checking");

  const [selectedFile, setSelectedFile] = useState(null);

  const [preview, setPreview] = useState(null);

  const [prediction, setPrediction] = useState(null);

  // Persistent browser identity for analytics partitioning.
  // This is a client identifier, not authenticated user identity.
  const [clientId] = useState(() => {
    const storageKey = "smart-recycling-client-id";
    let storedId = localStorage.getItem(storageKey);

    if (!storedId) {
      storedId = crypto.randomUUID();
      localStorage.setItem(storageKey, storedId);
    }

    return storedId;
  });

  const [history, setHistory] = useState(() => {
    try {
      const saved = JSON.parse(localStorage.getItem(HISTORY_STORAGE_KEY) || "[]");
      return Array.isArray(saved) ? saved.slice(0, HISTORY_LIMIT) : [];
    } catch {
      return [];
    }
  });

  const [analyticsLoading, setAnalyticsLoading] = useState(false);

  const [analyticsError, setAnalyticsError] = useState("");

  const [loading, setLoading] = useState(false);

  const [dragging, setDragging] = useState(false);

  const [error, setError] = useState("");

  const [message, setMessage] = useState("");

  const [filterClass, setFilterClass] = useState("All");


  // Theme preference
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem("smart-recycling-theme", theme);
  }, [theme]);


  // Persist analytics in this browser instead of a serverless filesystem.
  useEffect(() => {
    try {
      localStorage.setItem(
        HISTORY_STORAGE_KEY,
        JSON.stringify(history.slice(0, HISTORY_LIMIT))
      );
      setAnalyticsError("");
    } catch {
      setAnalyticsError("Browser storage is full. Export your analytics and clear older records.");
    }
  }, [history]);

  // Only the prediction service is remote; analytics remain in this browser.
  async function checkBackend() {
    setApiStatus("checking");
    try {
      const [healthResponse, classesResponse] = await Promise.all([
        fetch(API.health),
        fetch(API.classes)
      ]);
      if (!healthResponse.ok || !classesResponse.ok) throw new Error("Backend unavailable");
      const health = await healthResponse.json();
      const classes = await classesResponse.json();
      if (health.status !== "healthy" || !health.model_loaded) throw new Error("CNN model not ready");
      if (classes.num_classes !== 5) throw new Error("Unexpected class configuration");
      setApiStatus("online");
    } catch {
      setApiStatus("offline");
    }
  }

  useEffect(() => {
    checkBackend();
  }, []);


  // Create and clean up image preview
  useEffect(() => {
    if (!selectedFile) {
      setPreview(null);
      return;
    }

    const url = URL.createObjectURL(selectedFile);
    setPreview(url);

    return () => URL.revokeObjectURL(url);
  }, [selectedFile]);


  // File validation
  function chooseFile(file) {
    if (!file) return;

    setError("");
    setMessage("");
    setPrediction(null);

    if (!ALLOWED_TYPES.includes(file.type)) {
      setError("Unsupported format. Use JPG, PNG or WEBP.");
      return;
    }

    if (file.size > MAX_SIZE) {
      setError("Image exceeds the 10 MB limit.");
      return;
    }

    if (file.size === 0) {
      setError("The selected file is empty.");
      return;
    }

    setSelectedFile(file);
    setMessage("Image uploaded successfully. Ready to analyze.");
  }

  function handleDrop(event) {
    event.preventDefault();
    setDragging(false);
    chooseFile(event.dataTransfer.files?.[0]);
  }

  function resetImage() {
    setSelectedFile(null);
    setPreview(null);
    setPrediction(null);
    setError("");
    setMessage("");

    if (inputRef.current) {
      inputRef.current.value = "";
    }
  }


  // FastAPI prediction
  async function analyzeImage() {
    if (!selectedFile || loading) return;

    setLoading(true);
    setError("");
    setMessage("");
    setPrediction(null);

    try {
      const uploadFile = await prepareServerlessUpload(selectedFile);
      const formData = new FormData();
      formData.append("file", uploadFile);

      const response = await fetch(API.predict, {
        method: "POST",
        headers: {
          "X-Client-ID": clientId
        },
        body: formData
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Prediction failed.");
      }

      if (
        !data.predicted_class ||
        !Array.isArray(data.probabilities) ||
        data.probabilities.length !== 5 ||
        !data.record_id ||
        !data.created_at
      ) {
        throw new Error(
          "Invalid prediction response or database persistence confirmation."
        );
      }

      const probabilitySum = data.probabilities.reduce(
        (sum, item) => sum + item.probability,
        0
      );

      if (Math.abs(probabilitySum - 1) > 0.002) {
        throw new Error("Invalid probability distribution.");
      }

      setPrediction(data);
      setApiStatus("online");
      setMessage("Classification completed successfully.");

      const entry = {
        id: crypto.randomUUID(),
        filename: selectedFile.name,
        predictedClass: data.predicted_class,
        confidence: data.confidence_percent,
        inferenceTime: data.inference_time_ms,
        probabilities: data.probabilities,
        date: data.created_at
      };

      setHistory(previous => [entry, ...previous].slice(0, HISTORY_LIMIT));
      setAnalyticsError("");

      setFilterClass("All");

    } catch (err) {
      setError(err.message || "Unable to contact the backend.");
    } finally {
      setLoading(false);
    }
  }


  // Session analytics derived from actual predictions
  const distribution = useMemo(() => {
    return CLASSES.map(material => ({
      name: material.name,
      count: history.filter(
        item => item.predictedClass === material.name
      ).length,
      fill: material.color
    }));
  }, [history]);


  const totalScans = history.length;

  const averageConfidence = totalScans
    ? history.reduce((sum, item) => sum + item.confidence, 0) / totalScans
    : 0;

  const averageInference = totalScans
    ? history.reduce((sum, item) => sum + item.inferenceTime, 0) / totalScans
    : 0;

  const topClass = [...distribution].sort(
    (a, b) => b.count - a.count
  )[0];

  const trendData = history.slice(0, 12).reverse().map(
    (item, index) => ({
      scan: `#${index + 1}`,
      confidence: Number(item.confidence.toFixed(2))
    })
  );

  const classConfidence = CLASSES.map(material => {
    const items = history.filter(
      item => item.predictedClass === material.name
    );

    return {
      name: material.name,
      average: items.length
        ? items.reduce((sum, item) => sum + item.confidence, 0) / items.length
        : 0,
      fill: material.color
    };
  }).filter(item => history.some(
    record => record.predictedClass === item.name
  ));

  const filteredHistory = history.filter(
    item => filterClass === "All" || item.predictedClass === filterClass
  );


  // Interactive chart filtering
  function filterFromChart(entry) {
    const name = entry?.name || entry?.payload?.name;
    if (!name) return;

    setFilterClass(current => current === name ? "All" : name);
  }


  // Export session history
  function exportCSV() {
    if (!history.length) return;

    const headers = [
      "Timestamp",
      "Filename",
      "Predicted Class",
      "Confidence Percent",
      "Inference Time Ms"
    ];

    const rows = history.map(item => [
      item.date,
      item.filename,
      item.predictedClass,
      item.confidence,
      item.inferenceTime
    ]);

    const csv = [
      headers.join(","),
      ...rows.map(row => row.map(value =>
        `"${String(value).replaceAll('"', '""')}"`
      ).join(","))
    ].join("\n");

    const blob = new Blob([csv], {
      type: "text/csv;charset=utf-8;"
    });

    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");

    link.href = url;
    link.download = "smart_recycling_analytics.csv";
    link.click();

    URL.revokeObjectURL(url);
  }


  function clearHistory() {
    if (!history.length) return;

    if (!window.confirm(
      "Permanently delete all analytics saved in this browser? This cannot be undone."
    )) return;

    const deletedCount = history.length;
    setHistory([]);
    setFilterClass("All");
    setAnalyticsError("");
    setMessage(
      "Browser analytics cleared successfully (" + deletedCount + " records)."
    );
  }


  return (

    <div className={`app-shell ${theme}`}>

      {/* HEADER */}
      <header className="topbar">

        <div className="topbar-inner">

          <div className="brand">

            <div className="brand-logo">
              <Recycle size={24} />
            </div>

            <div>
              <div className="brand-name">
                Smart<span>Recycling</span>
              </div>

              <div className="brand-caption">
                INTELLIGENT WASTE CLASSIFICATION
              </div>
            </div>

          </div>


          <div className="header-actions">

            <div className={`api-status ${apiStatus}`}>
              <span className="status-dot" />

              {apiStatus === "online"
                ? "Backend Connected"
                : apiStatus === "offline"
                ? "Backend Offline"
                : "Connecting..."}
            </div>


            <motion.button
              className="theme-toggle"
              onClick={() => setTheme(
                theme === "light" ? "dark" : "light"
              )}
              whileHover={{ scale: 1.08, rotate: 12 }}
              whileTap={{ scale: 0.9 }}
              title="Toggle theme"
            >
              {theme === "light"
                ? <Moon size={19} />
                : <Sun size={19} />}
            </motion.button>

          </div>

        </div>

      </header>


      <main className="main-container">


        {/* HERO */}
        <motion.section
          className="hero"
          initial={{ opacity: 0, y: 18 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.5 }}
        >

          <div>
            <div className="eyebrow">
              <span /> AI-POWERED RECYCLING
            </div>

            <h1>
              Give waste a
              <br />
              <em>second life.</em>
            </h1>

            <p>
              Intelligent material recognition powered by
              a custom Convolutional Neural Network.
            </p>

            <div className="hero-tags">
              <span><Zap size={13} /> CNN V2</span>
              <span><Layers size={13} /> Five classes</span>
              <span><ShieldCheck size={13} /> AI analysis</span>
            </div>
          </div>


          <motion.div
            className="hero-art"
            animate={{ y: [0, -8, 0] }}
            transition={{
              duration: 5,
              repeat: Infinity,
              ease: "easeInOut"
            }}
          >
            <div className="hero-orbit orbit-one" />
            <div className="hero-orbit orbit-two" />

            <div className="hero-center">
              <Recycle size={62} />
            </div>

            <div className="hero-float">
              <Leaf size={22} />
            </div>
          </motion.div>

        </motion.section>


        {/* NAVIGATION */}
        <LayoutGroup>

          <nav className="dashboard-nav">

            <motion.button
              className={view === "classifier" ? "nav-tab active" : "nav-tab"}
              onClick={() => setView("classifier")}
              whileTap={{ scale: 0.96 }}
            >
              <ScanLine size={17} />
              Classifier

              {view === "classifier" && (
                <motion.span
                  className="nav-indicator"
                  layoutId="activeNavigation"
                />
              )}
            </motion.button>


            <motion.button
              className={view === "analytics" ? "nav-tab active" : "nav-tab"}
              onClick={() => setView("analytics")}
              whileTap={{ scale: 0.96 }}
            >
              <BarChart3 size={17} />
              Analytics

              {history.length > 0 && (
                <span className="nav-counter">
                  {history.length}
                </span>
              )}

              {view === "analytics" && (
                <motion.span
                  className="nav-indicator"
                  layoutId="activeNavigation"
                />
              )}
            </motion.button>


            <span className="session-label">
              <span /> BROWSER-SAVED DATA
            </span>

          </nav>

        </LayoutGroup>


        {/* PAGE TRANSITIONS */}
        <AnimatePresence mode="wait" initial={false}>

          {view === "classifier" ? (

            <motion.div
              key="classifier"
              initial={{ opacity: 0, y: 12 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -8 }}
              transition={{ duration: 0.25 }}
            >


              {/* KPI CARDS */}
              <section className="kpi-grid">

                <KPI
                  title="Total scans"
                  value={totalScans}
                  subtitle="Saved in this browser"
                  icon={<ScanLine size={18} />}
                />

                <KPI
                  title="Average confidence"
                  value={totalScans
                    ? `${averageConfidence.toFixed(1)}%`
                    : "—"}
                  subtitle="Across predictions"
                  icon={<Activity size={18} />}
                />

                <KPI
                  title="Average inference"
                  value={totalScans
                    ? `${averageInference.toFixed(1)} ms`
                    : "—"}
                  subtitle="Backend processing time"
                  icon={<Zap size={18} />}
                />

                <KPI
                  title="Most detected"
                  value={topClass?.count
                    ? topClass.name
                    : "—"}
                  subtitle={`${topClass?.count || 0} predictions`}
                  icon={<TrendingUp size={18} />}
                />

              </section>


              {/* MAIN WORKSPACE */}
              <section className="workspace-grid">


                {/* UPLOAD */}
                <DashboardCard
                  title="Image classification"
                  step="01 / INPUT"
                  description="Upload a material image to begin."
                  icon={<ImagePlus size={20} />}
                >

                  <input
                    ref={inputRef}
                    type="file"
                    accept="image/jpeg,image/png,image/webp,.jpg,.jpeg,.png,.webp"
                    className="hidden-input"
                    onChange={event =>
                      chooseFile(event.target.files?.[0])
                    }
                  />


                  {!preview ? (

                    <motion.div
                      className={`drop-zone ${dragging ? "dragging" : ""}`}
                      onClick={() => inputRef.current?.click()}
                      onDragOver={event => {
                        event.preventDefault();
                        setDragging(true);
                      }}
                      onDragLeave={event => {
                        event.preventDefault();
                        setDragging(false);
                      }}
                      onDrop={handleDrop}
                      role="button"
                      tabIndex={0}
                      onKeyDown={event => {
                        if (event.key === "Enter") {
                          inputRef.current?.click();
                        }
                      }}
                      whileHover={{ scale: 1.008 }}
                      whileTap={{ scale: 0.995 }}
                    >

                      <div className="upload-icon">
                        <UploadCloud size={34} />
                      </div>

                      <h3>Drop your image here</h3>

                      <p>
                        Drag and drop or browse your device
                      </p>

                      <span className="browse-button">
                        Browse files <ArrowRight size={15} />
                      </span>

                      <div className="file-formats">
                        JPG · PNG · WEBP · MAX 10 MB
                      </div>

                    </motion.div>

                  ) : (

                    <motion.div
                      className="image-preview-container"
                      initial={{ opacity: 0, scale: 0.97 }}
                      animate={{ opacity: 1, scale: 1 }}
                    >

                      <div className="image-preview">
                        <img
                          src={preview}
                          alt="Selected waste material"
                        />

                        <button
                          className="remove-button"
                          onClick={resetImage}
                        >
                          <X size={17} />
                        </button>
                      </div>

                      <div className="file-details">

                        <FileImage size={19} />

                        <div>
                          <strong>{selectedFile?.name || "No image selected"}</strong>
                          <span>{selectedFile ? formatBytes(selectedFile.size) : "0 B"}</span>
                        </div>

                        <CheckCircle2 className="file-check" />

                      </div>

                    </motion.div>

                  )}


                  <AnimatePresence>

                    {error && (
                      <motion.div
                        className="notice error"
                        initial={{ opacity: 0, y: -5 }}
                        animate={{ opacity: 1, y: 0 }}
                        exit={{ opacity: 0 }}
                      >
                        <AlertCircle size={16} />
                        {error}
                      </motion.div>
                    )}

                    {message && !error && (
                      <motion.div
                        className="notice success"
                        initial={{ opacity: 0, y: -5 }}
                        animate={{ opacity: 1, y: 0 }}
                        exit={{ opacity: 0 }}
                      >
                        <CheckCircle2 size={16} />
                        {message}
                      </motion.div>
                    )}

                  </AnimatePresence>


                  <motion.button
                    className="analyze-button"
                    onClick={analyzeImage}
                    disabled={
                      !selectedFile ||
                      loading ||
                      apiStatus !== "online"
                    }
                    whileHover={{ y: -2 }}
                    whileTap={{ scale: 0.98 }}
                  >

                    {loading ? (
                      <>
                        <span className="spinner" />
                        Analyzing...
                      </>
                    ) : (
                      <>
                        <ScanLine size={18} />
                        Analyze material
                        <ArrowRight className="button-arrow" size={17} />
                      </>
                    )}

                  </motion.button>


                  <div className="privacy-note">
                    <ShieldCheck size={15} />
                    Image processed in memory. No permanent upload storage.
                  </div>

                </DashboardCard>


                {/* PREDICTION RESULTS */}
                <DashboardCard
                  title="Prediction results"
                  step="02 / OUTPUT"
                  description="CNN V2 classification and confidence."
                  icon={<Activity size={20} />}
                >

                  <AnimatePresence mode="wait">

                    {!prediction ? (

                      <motion.div
                        key="empty"
                        className="empty-results"
                        initial={{ opacity: 0 }}
                        animate={{ opacity: 1 }}
                        exit={{ opacity: 0 }}
                      >

                        <motion.div
                          className="empty-icon"
                          animate={{ rotate: 360 }}
                          transition={{
                            duration: 20,
                            repeat: Infinity,
                            ease: "linear"
                          }}
                        >
                          <ScanLine size={39} />
                        </motion.div>

                        <h3>Ready when you are</h3>

                        <p>
                          Upload an image and let the AI
                          analyze its material category.
                        </p>

                        <span>
                          <CheckCircle2 size={14} />
                          Five-class recognition
                        </span>

                        <span>
                          <CheckCircle2 size={14} />
                          Detailed probability breakdown
                        </span>

                      </motion.div>

                    ) : (

                      <motion.div
                        key="results"
                        className="prediction-results"
                        initial={{ opacity: 0, y: 12 }}
                        animate={{ opacity: 1, y: 0 }}
                      >

                        <div className="complete-label">
                          <CheckCircle2 size={15} />
                          ANALYSIS COMPLETED
                        </div>


                        <div
                          className="prediction-highlight"
                          style={{
                            "--class-color": materialColor(
                              prediction.predicted_class
                            )
                          }}
                        >

                          <div className="prediction-symbol">
                            <Recycle size={29} />
                          </div>

                          <div className="prediction-name">
                            <span>DETECTED MATERIAL</span>
                            <h3>{prediction.predicted_class}</h3>
                          </div>

                          <div className="prediction-confidence">
                            <strong>
                              {prediction.confidence_percent.toFixed(2)}%
                            </strong>
                            <span>Confidence</span>
                          </div>

                        </div>


                        <div className="confidence-heading">
                          <span>Top prediction confidence</span>
                          <strong>
                            {prediction.confidence_percent.toFixed(2)}%
                          </strong>
                        </div>


                        <div className="confidence-track">
                          <motion.div
                            className="confidence-fill"
                            initial={{ width: 0 }}
                            animate={{
                              width: `${prediction.confidence_percent}%`
                            }}
                            transition={{ duration: 0.8 }}
                          />
                        </div>


                        <div className="probability-title">
                          <div>
                            <h3>Class probabilities</h3>
                            <span>All five model outputs</span>
                          </div>

                          <small>05 CLASSES</small>
                        </div>


                        <div className="probability-list">

                          {[...prediction.probabilities]
                            .sort((a, b) => b.probability - a.probability)
                            .map((item, index) => (

                              <motion.div
                                className="probability-item"
                                key={item.class_name}
                                initial={{ opacity: 0, x: 10 }}
                                animate={{ opacity: 1, x: 0 }}
                                transition={{ delay: index * 0.07 }}
                              >

                                <div className="probability-heading">

                                  <span>
                                    <i style={{
                                      background: materialColor(item.class_name)
                                    }} />
                                    {item.class_name}

                                    {item.class_name === prediction.predicted_class && (
                                      <small>TOP MATCH</small>
                                    )}
                                  </span>

                                  <strong>
                                    {item.percentage.toFixed(2)}%
                                  </strong>

                                </div>

                                <div className="probability-bar">
                                  <motion.div
                                    initial={{ width: 0 }}
                                    animate={{
                                      width: `${item.percentage}%`
                                    }}
                                    transition={{
                                      duration: 0.8,
                                      delay: index * 0.08
                                    }}
                                    style={{
                                      background: materialColor(item.class_name)
                                    }}
                                  />
                                </div>

                              </motion.div>

                            ))
                          }

                        </div>


                        <div className="prediction-meta">

                          <span>
                            <Clock3 size={14} />
                            {prediction.inference_time_ms.toFixed(1)} ms
                          </span>

                          <span>
                            <Server size={14} />
                            {prediction.device.toUpperCase()}
                          </span>

                        </div>


                        <button
                          className="reset-button"
                          onClick={resetImage}
                        >
                          <RefreshCw size={15} />
                          Analyze another image
                        </button>

                      </motion.div>

                    )}

                  </AnimatePresence>

                </DashboardCard>

              </section>


              {/* MATERIAL CARDS */}
              <section className="supported-section">

                <div className="section-heading">
                  <div>
                    <span>MODEL CAPABILITIES</span>
                    <h2>Five materials. One intelligent model.</h2>
                    <p>Categories currently supported by CNN V2.</p>
                  </div>

                  <span className="class-total">05 CLASSES</span>
                </div>


                <div className="material-grid">

                  {CLASSES.map((item, index) => (

                    <motion.div
                      className="material-card"
                      key={item.name}
                      initial={{ opacity: 0, y: 12 }}
                      whileInView={{ opacity: 1, y: 0 }}
                      viewport={{ once: true }}
                      whileHover={{ y: -5, scale: 1.02 }}
                      transition={{ delay: index * 0.05 }}
                    >

                      <span style={{ color: item.color }}>
                        <Recycle size={22} />
                      </span>

                      <strong>{item.name}</strong>

                    </motion.div>

                  ))}

                </div>

              </section>


              <div className="limitation-note">
                <Info size={18} />
                <div>
                  <strong>Closed-set classification notice</strong>
                  <p>
                    This model supports five classes only.
                    Unsupported materials may still receive
                    one of the five predictions. Confidence is
                    not a guarantee of correctness.
                  </p>
                </div>
              </div>

            </motion.div>

          ) : (


            /* ==================================================
               ANALYTICS VIEW
            ================================================== */

            <motion.div
              key="analytics"
              className="analytics-view"
              initial={{ opacity: 0, y: 12 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -8 }}
              transition={{ duration: 0.25 }}
            >

              <div className="analytics-header">
                <div>
                  <span>SESSION INSIGHTS</span>
                  <h2>Analytics overview</h2>
                  <p>
                    Explore your real classification activity.
                  </p>
                </div>

                <div className="analytics-actions">

                  <button
                    className="secondary-button"
                    onClick={exportCSV}
                    disabled={!history.length}
                  >
                    <Download size={15} />
                    Export CSV
                  </button>

                  <button
                    className="danger-button"
                    onClick={clearHistory}
                    disabled={!history.length}
                  >
                    <Trash2 size={15} />
                    Clear
                  </button>

                </div>
              </div>


              {/* ANALYTICS KPIs */}
              <section className="analytics-kpis">

                <KPI
                  title="Total analyzed"
                  value={totalScans}
                  subtitle="Current session"
                  icon={<ScanLine size={18} />}
                />

                <KPI
                  title="Average confidence"
                  value={totalScans
                    ? `${averageConfidence.toFixed(2)}%`
                    : "—"}
                  subtitle="Mean prediction confidence"
                  icon={<Activity size={18} />}
                />

                <KPI
                  title="Average inference"
                  value={totalScans
                    ? `${averageInference.toFixed(1)} ms`
                    : "—"}
                  subtitle="Backend time"
                  icon={<Zap size={18} />}
                />

                <KPI
                  title="Most detected"
                  value={topClass?.count
                    ? topClass.name
                    : "—"}
                  subtitle={`${topClass?.count || 0} predictions`}
                  icon={<TrendingUp size={18} />}
                />

              </section>


              {history.length === 0 ? (

                <div className="analytics-empty">

                  <BarChart3 size={45} />

                  <h3>Your analytics will appear here</h3>

                  <p>
                    Classify a few images to generate charts,
                    category distribution and confidence trends.
                  </p>

                  <button
                    className="primary-small"
                    onClick={() => setView("classifier")}
                  >
                    Start analyzing <ArrowRight size={15} />
                  </button>

                </div>

              ) : (

                <>

                  {/* FIRST CHART ROW */}
                  <section className="charts-grid">

                    <DashboardCard
                      title="Material distribution"
                      description="Click a category to filter the history."
                      icon={<Layers size={18} />}
                    >

                      <div className="donut-layout">

                        <div className="donut-chart">

                          <ResponsiveContainer width="100%" height={245}>

                            <PieChart>

                              <Pie
                                data={distribution.filter(item => item.count > 0)}
                                dataKey="count"
                                nameKey="name"
                                cx="50%"
                                cy="50%"
                                innerRadius={61}
                                outerRadius={91}
                                paddingAngle={4}
                                stroke="none"
                                isAnimationActive
                                animationDuration={900}
                                onClick={filterFromChart}
                              >

                                {distribution
                                  .filter(item => item.count > 0)
                                  .map(item => (
                                    <Cell
                                      key={item.name}
                                      fill={item.fill}
                                    />
                                  ))
                                }

                              </Pie>

                              <Tooltip content={<TooltipBox mode="count" />} />

                            </PieChart>

                          </ResponsiveContainer>


                          <div className="donut-center">
                            <strong>{totalScans}</strong>
                            <span>SCANS</span>
                          </div>

                        </div>


                        <div className="chart-legend">

                          {distribution.map(item => (

                            <button
                              className={
                                filterClass === item.name
                                  ? "legend-item selected"
                                  : "legend-item"
                              }
                              key={item.name}
                              onClick={() => setFilterClass(
                                current => current === item.name
                                  ? "All"
                                  : item.name
                              )}
                            >

                              <i style={{ background: item.fill }} />

                              <span>{item.name}</span>

                              <strong>{item.count}</strong>

                            </button>

                          ))}

                        </div>

                      </div>

                    </DashboardCard>


                    <DashboardCard
                      title="Confidence trend"
                      description="Confidence across your latest predictions."
                      icon={<TrendingUp size={18} />}
                    >

                      <ResponsiveContainer width="100%" height={260}>

                        <AreaChart
                          data={trendData}
                          margin={{
                            top: 10,
                            right: 10,
                            left: -15,
                            bottom: 0
                          }}
                        >

                          <defs>
                            <linearGradient
                              id="confidenceGradient"
                              x1="0"
                              y1="0"
                              x2="0"
                              y2="1"
                            >
                              <stop
                                offset="0%"
                                stopColor="#22b98a"
                                stopOpacity={0.3}
                              />
                              <stop
                                offset="100%"
                                stopColor="#22b98a"
                                stopOpacity={0}
                              />
                            </linearGradient>
                          </defs>

                          <CartesianGrid
                            stroke="var(--grid)"
                            strokeDasharray="4 5"
                            vertical={false}
                          />

                          <XAxis
                            dataKey="scan"
                            axisLine={false}
                            tickLine={false}
                            tick={{ fill: "var(--muted)", fontSize: 10 }}
                          />

                          <YAxis
                            domain={[0, 100]}
                            axisLine={false}
                            tickLine={false}
                            tick={{ fill: "var(--muted)", fontSize: 10 }}
                            tickFormatter={value => `${value}%`}
                          />

                          <Tooltip content={<TooltipBox />} />

                          <Area
                            type="monotone"
                            dataKey="confidence"
                            name="Confidence"
                            stroke="#22b98a"
                            strokeWidth={3}
                            fill="url(#confidenceGradient)"
                            isAnimationActive
                            animationDuration={1000}
                          />

                        </AreaChart>

                      </ResponsiveContainer>

                    </DashboardCard>

                  </section>


                  {/* SECOND CHART ROW */}
                  <section className="charts-grid">

                    <DashboardCard
                      title="Average confidence by class"
                      description="Average confidence for detected categories."
                      icon={<Activity size={18} />}
                    >

                      <ResponsiveContainer width="100%" height={250}>

                        <BarChart
                          data={classConfidence}
                          margin={{
                            top: 15,
                            right: 10,
                            left: -18,
                            bottom: 0
                          }}
                        >

                          <CartesianGrid
                            stroke="var(--grid)"
                            strokeDasharray="4 5"
                            vertical={false}
                          />

                          <XAxis
                            dataKey="name"
                            axisLine={false}
                            tickLine={false}
                            tick={{ fill: "var(--muted)", fontSize: 10 }}
                          />

                          <YAxis
                            domain={[0, 100]}
                            axisLine={false}
                            tickLine={false}
                            tick={{ fill: "var(--muted)", fontSize: 10 }}
                            tickFormatter={value => `${value}%`}
                          />

                          <Tooltip content={<TooltipBox />} />

                          <Bar
                            dataKey="average"
                            name="Average confidence"
                            radius={[7, 7, 0, 0]}
                            isAnimationActive
                            animationDuration={900}
                          >

                            {classConfidence.map(item => (
                              <Cell
                                key={item.name}
                                fill={item.fill}
                              />
                            ))}

                          </Bar>

                        </BarChart>

                      </ResponsiveContainer>

                    </DashboardCard>


                    <DashboardCard
                      title="Session insights"
                      description="Statistics from your current session."
                      icon={<Sparkles size={18} />}
                    >

                      <div className="insights-list">

                        <Insight
                          label="Most detected class"
                          value={topClass?.name || "—"}
                        />

                        <Insight
                          label="Detection count"
                          value={topClass?.count || 0}
                        />

                        <Insight
                          label="Distinct classes detected"
                          value={`${distribution.filter(
                            item => item.count > 0
                          ).length} / 5`}
                        />

                        <Insight
                          label="Highest confidence"
                          value={`${Math.max(
                            ...history.map(item => item.confidence)
                          ).toFixed(2)}%`}
                        />

                        <Insight
                          label="Lowest confidence"
                          value={`${Math.min(
                            ...history.map(item => item.confidence)
                          ).toFixed(2)}%`}
                        />

                      </div>


                      <div className="analytics-note">
                        <Info size={15} />
                        Session statistics are not model accuracy metrics.
                      </div>

                    </DashboardCard>

                  </section>


                  {/* HISTORY TABLE */}
                  <DashboardCard
                    title="Prediction history"
                    description="Filter and inspect your classification activity."
                    icon={<Filter size={18} />}
                  >

                    <div className="history-toolbar">

                      <span>{filteredHistory.length} records</span>

                      <select
                        value={filterClass}
                        onChange={event =>
                          setFilterClass(event.target.value)
                        }
                      >

                        <option value="All">All categories</option>

                        {CLASSES.map(item => (
                          <option
                            key={item.name}
                            value={item.name}
                          >
                            {item.name}
                          </option>
                        ))}

                      </select>

                    </div>


                    <div className="history-table">

                      <div className="history-head">
                        <span>IMAGE</span>
                        <span>PREDICTION</span>
                        <span>CONFIDENCE</span>
                        <span>TIME</span>
                      </div>


                      <AnimatePresence initial={false}>

                        {filteredHistory.slice(0, 30).map(item => (

                          <motion.div
                            key={item.id}
                            className="history-row"
                            layout
                            initial={{ opacity: 0, y: 8 }}
                            animate={{ opacity: 1, y: 0 }}
                            exit={{ opacity: 0, x: -10 }}
                          >

                            <span className="history-filename">
                              <FileImage size={15} />
                              {item.filename}
                            </span>

                            <span className="history-class">
                              <i style={{
                                background: materialColor(item.predictedClass)
                              }} />
                              {item.predictedClass}
                            </span>

                            <strong>
                              {item.confidence.toFixed(2)}%
                            </strong>

                            <span>
                              {new Date(item.date).toLocaleTimeString()}
                            </span>

                          </motion.div>

                        ))}

                      </AnimatePresence>


                      {!filteredHistory.length && (
                        <div className="no-history">
                          No matching predictions.
                        </div>
                      )}

                    </div>

                  </DashboardCard>

                </>

              )}


              {analyticsLoading && (
                <div className="analytics-disclaimer">
                  <RefreshCw size={17} />
                  Loading your saved analytics from the database...
                </div>
              )}

              {analyticsError && (
                <div className="analytics-disclaimer">
                  <AlertCircle size={17} />
                  {analyticsError}
                </div>
              )}

              <div className="analytics-disclaimer">
                <ShieldCheck size={17} />
                Analytics are persistently stored in the database for this browser.
                They represent classification activity, not validation accuracy
                or model performance measurements.
                This browser identifier is not an authenticated account.
              </div>

            </motion.div>

          )}

        </AnimatePresence>


        {/* FOOTER */}
        <footer className="footer">

          <div>
            <Recycle size={17} />
            <strong>Smart Recycling AI</strong>
          </div>

          <span>Powered by CNN Augmentation V2</span>

          <small>RESEARCH PROTOTYPE · V2.0</small>

        </footer>

      </main>

    </div>

  );

}


// ============================================================
// REUSABLE COMPONENTS
// ============================================================

function KPI({ title, value, subtitle, icon }) {

  return (

    <motion.div
      className="dashboard-card kpi-card"
      whileHover={{ y: -4 }}
      transition={{ duration: 0.2 }}
    >

      <div className="kpi-header">
        <span>{title}</span>
        {icon}
      </div>

      <strong>{value}</strong>

      <small>{subtitle}</small>

    </motion.div>

  );

}


function DashboardCard({
  children,
  title,
  step,
  description,
  icon
}) {

  return (

    <motion.section
      className="dashboard-card"
      whileHover={{
        y: -2,
        transition: { duration: 0.2 }
      }}
    >

      <div className="card-heading">

        <div>
          {step && <span className="card-step">{step}</span>}

          <h2>{title}</h2>

          {description && <p>{description}</p>}
        </div>

        {icon && (
          <div className="card-icon">
            {icon}
          </div>
        )}

      </div>

      {children}

    </motion.section>

  );

}


function Insight({ label, value }) {

  return (

    <div className="insight-row">

      <span>{label}</span>

      <strong>{value}</strong>

    </div>

  );

}


export default App;
