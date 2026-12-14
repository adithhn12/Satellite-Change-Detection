import React, { useState, useEffect, useRef } from 'react';
import { 
  LayoutDashboard, 
  Map, 
  History, 
  Upload, 
  Download, 
  Trash2, 
  RefreshCw, 
  FileText, 
  Search, 
  Filter, 
  AlertCircle, 
  ArrowRight,
  TrendingUp,
  Info,
  Layers,
  Activity,
  Cpu
} from 'lucide-react';
import {
  Chart as ChartJS,
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  BarElement,
  ArcElement,
  Title,
  Tooltip,
  Legend,
} from 'chart.js';
import { Line } from 'react-chartjs-2';

ChartJS.register(
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  BarElement,
  ArcElement,
  Title,
  Tooltip,
  Legend
);

const API_BASE = "http://localhost:5000";

const CLASSES = [
  "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", 
  "Industrial", "Pasture", "PermanentCrop", "Residential", 
  "River", "SeaLake"
];

const CLASS_COLORS = {
  AnnualCrop: "#10b981", 
  Forest: "#047857", 
  HerbaceousVegetation: "#34d399", 
  Highway: "#475569", 
  Industrial: "#8b5cf6", 
  Pasture: "#84cc16", 
  PermanentCrop: "#059669", 
  Residential: "#f97316", 
  River: "#0ea5e9", 
  SeaLake: "#1d4ed8" 
};

const TRANSITION_EXPLANATIONS = {
  "Forest_Residential": "Deforestation (Urban Expansion): Densely forested land is being replaced by housing projects. This results in direct loss of forest biomass, reduction in localized carbon-capture capacity, disruption of native animal habitats, and increases the urban heat island effect.",
  "Forest_Industrial": "Industrial Expansion (Forest Loss): Tree canopy cleared for factory units. This represents a heavy environmental shift, raising risks of industrial runoff, atmospheric carbon spikes, soil degradation, and localized industrial pollution.",
  "AnnualCrop_Industrial": "Agricultural Land Loss (Industrial Development): Productive croplands transformed into commercial structures. This shift reduces local agricultural output, disrupts topsoil ecology, and impacts regional crop yields.",
  "PermanentCrop_Industrial": "Agricultural Land Loss (Industrial Development): Orchard/vineyard land transformed into industrial assets. Causes loss of long-term perennial crop cover and agricultural productivity.",
  "AnnualCrop_Residential": "Agricultural Land Loss (Urban Expansion): Farming plots converted into residential zones. Shifts the local economic profile from farming to housing and increases non-permeable land cover, affecting drainage.",
  "PermanentCrop_Residential": "Agricultural Land Loss (Urban Expansion): Long-term plantations replaced by housing estates. Reduces soil vegetative hold and increases municipal water demands.",
  "River_Industrial": "Water Resource Risk (Industrial Runoff & Encroachment): Construction close to water basins. Raises critical environmental hazards, including potential chemical runoff, channel erosion, and disruption of riverine ecology.",
  "River_Residential": "Urban Riparian Encroachment: Residential projects extending into river paths. Raises flooding vulnerability and risks sewage contamination of local freshwaters."
};

function getEcologicalExplanation(oldClass, newClass) {
  if (oldClass === newClass) {
    return "Stable Land Cover: No active transition detected. The regional ecosystem remains stable, preserving current carbon absorption and hydrological properties.";
  }
  
  const key = `${oldClass}_${newClass}`;
  if (TRANSITION_EXPLANATIONS[key]) {
    return TRANSITION_EXPLANATIONS[key];
  }
  
  if (newClass === "Residential" || newClass === "Industrial" || newClass === "Highway") {
    return `Urbanization & Infrastructure Development: Conversion of natural/semi-natural land (${oldClass}) into built-up infrastructure (${newClass}). This increases artificial surface area, reduces rain-water filtration, and alters local drainage patterns.`;
  }
  if (newClass === "Forest") {
    return `Afforestation / Natural Regeneration: Land cover (${oldClass}) transitioning into forest canopy. This is an ecologically positive shift that increases carbon sequestration, prevents soil erosion, and promotes regional biodiversity.`;
  }
  if (newClass === "SeaLake" || newClass === "River") {
    return `Water Body Expansion: Shift from ${oldClass} to open water cover. This could indicate localized flooding, seasonal reservoir pooling, rising water tables, or successful wetland restoration.`;
  }
  
  return `Land Cover Transition: A change from ${oldClass} to ${newClass} has been identified. This transition represents a shift in local ecological systems and should be reviewed for regional planning impact.`;
}

function App() {
  const oldInputRef = useRef(null);
  const newInputRef = useRef(null);
  const autoencoderInputRef = useRef(null);

  const [activeTab, setActiveTab] = useState('dashboard');
  const [history, setHistory] = useState([]);
  const [analytics, setAnalytics] = useState(null);
  const [message, setMessage] = useState(null);
  const [samples, setSamples] = useState([]);

  // Change Detection Page State
  const [oldImage, setOldImage] = useState(null);
  const [oldPreview, setOldPreview] = useState(null);
  const [oldSampleUrl, setOldSampleUrl] = useState(null);
  const [newImage, setNewImage] = useState(null);
  const [newPreview, setNewPreview] = useState(null);
  const [newSampleUrl, setNewSampleUrl] = useState(null);
  const [changeResult, setChangeResult] = useState(null);
  const [detectingChange, setDetectingChange] = useState(false);
  const [vizTab, setVizTab] = useState('saliency'); 

  // Autoencoder Page State
  const [aeImage, setAeImage] = useState(null);
  const [aePreview, setAePreview] = useState(null);
  const [aeSampleUrl, setAeSampleUrl] = useState(null);
  const [aeDegradation, setAeDegradation] = useState('noise'); 
  const [aeResult, setAeResult] = useState(null);
  const [restoringImage, setRestoringImage] = useState(false);

  // History Filters
  const [searchQuery, setSearchQuery] = useState('');
  const [classFilter, setClassFilter] = useState('');

  useEffect(() => {
    fetchHistory();
    fetchAnalytics();
    fetchSamples();
  }, []);

  const fetchHistory = async () => {
    try {
      const res = await fetch(`${API_BASE}/history`);
      const data = await res.json();
      if (Array.isArray(data)) {
        setHistory(data);
      }
    } catch (err) {
      console.error("Error fetching history:", err);
    }
  };

  const fetchAnalytics = async () => {
    try {
      const res = await fetch(`${API_BASE}/analytics`);
      const data = await res.json();
      if (data && !data.status) {
        setAnalytics(data);
      }
    } catch (err) {
      console.error("Error fetching analytics:", err);
    }
  };

  const fetchSamples = async () => {
    try {
      const res = await fetch(`${API_BASE}/samples`);
      const data = await res.json();
      if (Array.isArray(data)) {
        setSamples(data);
      }
    } catch (err) {
      console.error("Error fetching samples:", err);
    }
  };

  const showNotification = (text, type = "success") => {
    setMessage({ text, type });
    setTimeout(() => setMessage(null), 5000);
  };

  // Change Detection Handlers
  const handleOldUpload = (e) => {
    const file = e.target.files[0];
    if (file) {
      setOldImage(file);
      setOldPreview(URL.createObjectURL(file));
      setOldSampleUrl(null);
      setChangeResult(null);
    }
  };

  const handleNewUpload = (e) => {
    const file = e.target.files[0];
    if (file) {
      setNewImage(file);
      setNewPreview(URL.createObjectURL(file));
      setNewSampleUrl(null);
      setChangeResult(null);
    }
  };

  const selectSampleForDetector = (sample, target) => {
    const fullUrl = `${API_BASE}${sample.url}`;
    if (target === 'T1') {
      setOldPreview(fullUrl);
      setOldSampleUrl(sample.url);
      setOldImage(null); // Clear upload file
    } else {
      setNewPreview(fullUrl);
      setNewSampleUrl(sample.url);
      setNewImage(null); // Clear upload file
    }
    setChangeResult(null);
  };

  const triggerChangeDetection = async () => {
    if ((!oldImage && !oldSampleUrl) || (!newImage && !newSampleUrl)) {
      showNotification("Please select both T1 (Before) and T2 (After) images first.", "error");
      return;
    }
    setDetectingChange(true);
    const formData = new FormData();
    
    // Add T1
    if (oldImage) {
      formData.append("old_image", oldImage);
    } else {
      // Helper to fetch file from sample url and append it
      try {
        const response = await fetch(`${API_BASE}${oldSampleUrl}`);
        const blob = await response.blob();
        formData.append("old_image", blob, "before_sample.jpg");
      } catch (err) {
        showNotification("Failed to fetch T1 sample image", "error");
        setDetectingChange(false);
        return;
      }
    }
    
    // Add T2
    if (newImage) {
      formData.append("new_image", newImage);
    } else {
      try {
        const response = await fetch(`${API_BASE}${newSampleUrl}`);
        const blob = await response.blob();
        formData.append("new_image", blob, "after_sample.jpg");
      } catch (err) {
        showNotification("Failed to fetch T2 sample image", "error");
        setDetectingChange(false);
        return;
      }
    }

    try {
      const res = await fetch(`${API_BASE}/change_detection`, {
        method: "POST",
        body: formData
      });
      const data = await res.json();
      if (data.impact) {
        setChangeResult(data);
        showNotification("Change detection completed!", "success");
        fetchHistory();
        fetchAnalytics();
      } else {
        showNotification(data.message || "Failed to detect change", "error");
      }
    } catch (err) {
      showNotification("Server error during change detection", "error");
    } finally {
      setDetectingChange(false);
    }
  };

  // Autoencoder Handlers
  const handleAeUpload = (e) => {
    const file = e.target.files[0];
    if (file) {
      setAeImage(file);
      setAePreview(URL.createObjectURL(file));
      setAeSampleUrl(null);
      setAeResult(null);
    }
  };

  const selectSampleForAe = (sample) => {
    const fullUrl = `${API_BASE}${sample.url}`;
    setAePreview(fullUrl);
    setAeSampleUrl(sample.url);
    setAeImage(null); // Clear upload file
    setAeResult(null);
  };

  const triggerRestoration = async () => {
    if (!aeImage && !aeSampleUrl) {
      showNotification("Please upload an image or select a sample first.", "error");
      return;
    }
    setRestoringImage(true);
    const formData = new FormData();
    formData.append("degradation_type", aeDegradation);
    
    if (aeImage) {
      formData.append("image", aeImage);
    } else {
      formData.append("sample_url", aeSampleUrl);
    }

    try {
      const res = await fetch(`${API_BASE}/restore`, {
        method: "POST",
        body: formData
      });
      const data = await res.json();
      if (data.status === "success") {
        setAeResult(data);
        showNotification("Autoencoder restoration complete!", "success");
      } else {
        showNotification(data.message || "Restoration failed", "error");
      }
    } catch (err) {
      showNotification("Server error during Autoencoder restoration", "error");
    } finally {
      setRestoringImage(false);
    }
  };

  const handleDeleteEvent = async (id) => {
    if (!window.confirm("Are you sure you want to delete this event from history?")) return;
    try {
      const res = await fetch(`${API_BASE}/history/${id}`, { method: "DELETE" });
      const data = await res.json();
      if (data.status === "success") {
        showNotification("Record deleted successfully", "success");
        fetchHistory();
        fetchAnalytics();
      } else {
        showNotification(data.message || "Failed to delete record", "error");
      }
    } catch (err) {
      showNotification("Server error during deletion", "error");
    }
  };

  const filteredHistory = history.filter(item => {
    const matchesSearch = 
      item.old_image_name.toLowerCase().includes(searchQuery.toLowerCase()) ||
      item.new_image_name.toLowerCase().includes(searchQuery.toLowerCase()) ||
      item.impact.toLowerCase().includes(searchQuery.toLowerCase());
    const matchesClass = 
      !classFilter || 
      item.old_class === classFilter || 
      item.new_class === classFilter;
    return matchesSearch && matchesClass;
  });

  const getTrendChartData = () => {
    if (!analytics || !analytics.trends) return { labels: [], datasets: [] };
    const labels = Object.keys(analytics.trends);
    const data = Object.values(analytics.trends);
    return {
      labels,
      datasets: [{
        label: 'Change Detections Over Time',
        data,
        fill: true,
        borderColor: '#0284c7',
        backgroundColor: 'rgba(14, 165, 233, 0.1)',
        tension: 0.4
      }]
    };
  };

  return (
    <div className="bg-slate-50 text-slate-800 min-h-screen font-sans">
      {/* Banner Message */}
      {message && (
        <div className={`fixed top-5 right-5 z-50 flex items-center gap-3 px-4 py-3 rounded-lg shadow-2xl transition-all duration-300 border ${
          message.type === 'error' ? 'bg-red-50 border-red-200 text-red-800' :
          message.type === 'info' ? 'bg-blue-50 border-blue-200 text-blue-800' :
          'bg-emerald-50 border-emerald-200 text-emerald-800'
        }`}>
          <AlertCircle className="w-5 h-5 flex-shrink-0" />
          <span className="text-sm font-semibold">{message.text}</span>
        </div>
      )}

      {/* Main Container */}
      <div className="flex flex-col min-h-screen">
        
        {/* Navigation Header */}
        <header className="border-b border-slate-200 bg-white sticky top-0 z-40 px-6 py-4 flex items-center justify-between shadow-sm">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-xl bg-gradient-to-tr from-sky-500 to-emerald-500 flex items-center justify-center shadow-md">
              <Map className="w-5 h-5 text-white" />
            </div>
            <div>
              <h1 className="text-xl font-extrabold tracking-tight text-slate-900 leading-none">
                GeoVision
              </h1>
              <p className="text-xs text-slate-500 font-medium mt-1">Dual-CNN Change Detection & Image Restoration</p>
            </div>
          </div>

          <nav className="flex items-center gap-1">
            {[
              { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard },
              { id: 'detector', label: 'Change Detector', icon: Map },
              { id: 'autoencoder', label: 'Atmospheric Autoencoder', icon: Cpu },
              { id: 'history', label: 'History & Reports', icon: History }
            ].map(tab => {
              const Icon = tab.icon;
              const isActive = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  onClick={() => setActiveTab(tab.id)}
                  className={`flex items-center gap-2 px-4 py-2 rounded-xl text-sm font-medium transition-all ${
                    isActive 
                      ? 'bg-slate-100 text-sky-700 shadow-sm border border-slate-200/60' 
                      : 'text-slate-600 hover:text-slate-900 hover:bg-slate-50'
                  }`}
                >
                  <Icon className="w-4 h-4" />
                  <span>{tab.label}</span>
                </button>
              );
            })}
          </nav>
        </header>

        {/* Main Content Area */}
        <main className="flex-1 p-8 max-w-7xl mx-auto w-full">

          {/* DASHBOARD TAB */}
          {activeTab === 'dashboard' && (
            <div className="space-y-8 animate-fadeIn">
              
              {/* Dashboard Stats */}
              <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
                <div className="bg-white border border-slate-100 p-6 rounded-2xl shadow-sm hover:shadow transition-all">
                  <p className="text-xs font-semibold text-slate-400 uppercase font-mono">Total Analyzed Events</p>
                  <h3 className="text-3xl font-extrabold text-slate-800 mt-2 font-mono">
                    {analytics?.total_events || 0}
                  </h3>
                  <div className="text-[11px] text-sky-600 mt-1 font-mono">Detections cataloged in database</div>
                </div>

                <div className="bg-white border border-slate-100 p-6 rounded-2xl shadow-sm hover:shadow transition-all">
                  <p className="text-xs font-semibold text-slate-400 uppercase font-mono">Changes Detected</p>
                  <h3 className="text-3xl font-extrabold text-emerald-600 mt-2 font-mono">
                    {analytics?.changes_detected || 0}
                  </h3>
                  <div className="text-[11px] text-emerald-600 mt-1 font-mono">
                    {analytics?.total_events ? `${Math.round((analytics.changes_detected / analytics.total_events) * 100)}% transition rate` : '0%'}
                  </div>
                </div>

                <div className="bg-white border border-slate-100 p-6 rounded-2xl shadow-sm hover:shadow transition-all">
                  <p className="text-xs font-semibold text-slate-400 uppercase font-mono">Avg Environmental Risk Score</p>
                  <h3 className="text-3xl font-extrabold text-purple-600 mt-2 font-mono">
                    {analytics?.avg_risk ? `${analytics.avg_risk}%` : "0%"}
                  </h3>
                  <div className="text-[11px] text-purple-600 mt-1 font-mono">Calculated for changed cells</div>
                </div>
              </div>

              {/* Charts & Transition Flows */}
              <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
                
                {/* Chart */}
                <div className="bg-white border border-slate-100 p-6 rounded-2xl shadow-sm lg:col-span-2">
                  <h4 className="text-sm font-semibold text-slate-700 uppercase tracking-wider mb-6 flex items-center gap-2">
                    <TrendingUp className="w-4 h-4 text-sky-600" />
                    Temporal Change Frequency
                  </h4>
                  <div className="h-64">
                    {analytics?.trends && Object.keys(analytics.trends).length > 0 ? (
                      <Line 
                        data={getTrendChartData()} 
                        options={{
                          responsive: true,
                          maintainAspectRatio: false,
                          plugins: { legend: { display: false } },
                          scales: {
                            y: { grid: { color: '#f1f5f9' }, ticks: { color: '#64748b' } },
                            x: { grid: { display: false }, ticks: { color: '#64748b' } }
                          }
                        }} 
                      />
                    ) : (
                      <div className="h-full flex items-center justify-center text-slate-400 text-sm">No analysis history available. Run some detections first!</div>
                    )}
                  </div>
                </div>

                {/* Transitions Matrix Flow Widget */}
                <div className="bg-white border border-slate-100 p-6 rounded-2xl shadow-sm flex flex-col">
                  <h4 className="text-sm font-semibold text-slate-700 uppercase tracking-wider mb-4 flex items-center gap-2">
                    <Activity className="w-4 h-4 text-purple-600" />
                    Ecological Transition Flows
                  </h4>
                  <p className="text-xs text-slate-400 mb-4">Flow breakdown of land use transformations detected across all multi-temporal uploads.</p>
                  
                  <div className="flex-1 overflow-y-auto space-y-3 pr-1 max-h-[220px]">
                    {analytics?.transitions && analytics.transitions.length > 0 ? (
                      analytics.transitions.map((trans, idx) => (
                        <div key={idx} className="flex items-center justify-between p-2 rounded-xl bg-slate-50 border border-slate-100 text-xs">
                          <div className="flex items-center gap-1.5 font-semibold text-slate-700">
                            <span>{trans.from}</span>
                            <ArrowRight className="w-3 h-3 text-slate-400" />
                            <span className="text-slate-900">{trans.to}</span>
                          </div>
                          <span className="px-2 py-0.5 rounded-full font-mono bg-purple-50 text-purple-700 border border-purple-200 font-bold">
                            {trans.count} {trans.count === 1 ? 'event' : 'events'}
                          </span>
                        </div>
                      ))
                    ) : (
                      <div className="h-full flex items-center justify-center text-slate-400 text-center py-8 text-xs">No active ecological transitions stored.</div>
                    )}
                  </div>
                </div>
              </div>

              {/* Recent Events Panel */}
              <div className="bg-white border border-slate-100 p-6 rounded-2xl shadow-sm">
                <h4 className="text-sm font-semibold text-slate-700 uppercase tracking-wider mb-6">Recent Detections</h4>
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-sm border-collapse">
                    <thead>
                      <tr className="border-b border-slate-100 text-slate-400 font-mono text-xs">
                        <th className="pb-3">Timestamp</th>
                        <th className="pb-3">Before State (T1)</th>
                        <th className="pb-3">After State (T2)</th>
                        <th className="pb-3">Impact</th>
                        <th className="pb-3">Risk Score</th>
                        <th className="pb-3">Change?</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {history.slice(0, 5).map(item => (
                        <tr key={item.id} className="text-slate-600 hover:bg-slate-50/50">
                          <td className="py-4 text-xs font-mono">{new Date(item.timestamp).toLocaleString()}</td>
                          <td className="py-4 font-semibold text-slate-800">{item.old_class}</td>
                          <td className="py-4 font-semibold text-slate-800">{item.new_class}</td>
                          <td className="py-4 text-xs text-slate-500">{item.impact}</td>
                          <td className="py-4 font-mono font-bold text-slate-700">{item.risk_score}%</td>
                          <td className="py-4">
                            <span className={`px-2 py-0.5 rounded text-[10px] font-mono ${
                              item.change_detected ? 'bg-red-50 border border-red-200 text-red-600' : 'bg-slate-100 text-slate-500'
                            }`}>
                              {item.change_detected ? 'CHANGED' : 'STABLE'}
                            </span>
                          </td>
                        </tr>
                      ))}
                      {history.length === 0 && (
                        <tr>
                          <td colSpan="6" className="text-center py-6 text-slate-400">No detection events found. Use the Change Detector to process images.</td>
                        </tr>
                      )}
                    </tbody>
                  </table>
                </div>
              </div>

            </div>
          )}

          {/* CHANGE DETECTOR TAB */}
          {activeTab === 'detector' && (
            <div className="space-y-8 animate-fadeIn">
              {/* Clickable Quick-Load Samples */}
              {samples.length > 0 && (
                <div className="bg-white border border-slate-200 rounded-3xl p-6 shadow-sm space-y-3">
                  <div className="flex items-center gap-2">
                    <Layers className="w-4 h-4 text-sky-600" />
                    <h4 className="text-xs font-bold text-slate-700 uppercase tracking-widest font-mono">Quick-Load Demo Satellite Tiles</h4>
                  </div>
                  <p className="text-xs text-slate-400">Click a sample to load it into either T1 (Before) or T2 (After) workspace immediately.</p>
                  
                  <div className="flex gap-2 overflow-x-auto pb-2 scrollbar-thin">
                    {samples.slice(0, 10).map((sample, idx) => (
                      <div key={idx} className="flex-shrink-0 flex flex-col items-center gap-1.5 p-2 rounded-xl bg-slate-50 border border-slate-100 hover:border-slate-300 transition-all">
                        <img 
                          src={`${API_BASE}${sample.url}`} 
                          className="w-12 h-12 object-contain rounded-lg border border-slate-200 shadow-sm" 
                          alt={sample.name} 
                        />
                        <div className="flex gap-1">
                          <button
                            onClick={() => selectSampleForDetector(sample, 'T1')}
                            className="px-1.5 py-0.5 bg-sky-50 hover:bg-sky-100 text-sky-700 border border-sky-200 rounded text-[9px] font-bold"
                          >
                            Set T1
                          </button>
                          <button
                            onClick={() => selectSampleForDetector(sample, 'T2')}
                            className="px-1.5 py-0.5 bg-emerald-50 hover:bg-emerald-100 text-emerald-700 border border-emerald-200 rounded text-[9px] font-bold"
                          >
                            Set T2
                          </button>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              <div className="bg-white border border-slate-200 rounded-3xl p-8 shadow-sm relative overflow-hidden">
                <h3 className="text-xl font-extrabold text-slate-900 mb-2">Multi-Temporal Change Detection</h3>
                <p className="text-slate-500 text-sm mb-8">Upload two aligned satellite photos taken at different periods to classify land cover changes using the deep CNN model.</p>

                <div className="grid grid-cols-1 md:grid-cols-2 gap-8">
                  {/* Before Upload */}
                  <div className="space-y-4">
                    <label className="block text-xs font-bold text-sky-700 uppercase tracking-widest font-mono text-center">T1: Before Satellite Image</label>
                    <div 
                      onClick={() => oldInputRef.current?.click()}
                      className={`border border-dashed rounded-2xl p-4 flex flex-col items-center justify-center gap-3 cursor-pointer transition-all mx-auto aspect-square w-64 max-w-full shadow-sm hover:shadow ${
                        oldPreview 
                          ? 'border-slate-300 bg-white' 
                          : 'border-slate-200 hover:border-slate-300 bg-slate-50/40 hover:bg-slate-50/80'
                      }`}
                    >
                      {oldPreview ? (
                        <div className="relative w-full h-full">
                          <img src={oldPreview} className="w-full h-full object-contain rounded-xl" alt="T1 preview" />
                          <div className="absolute inset-0 bg-slate-950/40 opacity-0 hover:opacity-100 transition-opacity flex items-center justify-center rounded-xl">
                            <span className="text-white text-xs font-bold bg-slate-900/90 px-3 py-1.5 rounded-lg">Change Image</span>
                          </div>
                        </div>
                      ) : (
                        <>
                          <div className="w-12 h-12 rounded-full bg-slate-100 flex items-center justify-center">
                            <Upload className="w-5 h-5 text-slate-500" />
                          </div>
                          <div className="text-center">
                            <span className="text-sm font-semibold text-slate-700 block">Upload T1 Image</span>
                            <span className="text-[10px] text-slate-400">JPG or PNG</span>
                          </div>
                        </>
                      )}
                      <input 
                        type="file" 
                        ref={oldInputRef} 
                        onChange={handleOldUpload} 
                        className="hidden" 
                        accept="image/*" 
                      />
                    </div>
                  </div>

                  {/* After Upload */}
                  <div className="space-y-4">
                    <label className="block text-xs font-bold text-sky-700 uppercase tracking-widest font-mono text-center">T2: After Satellite Image</label>
                    <div 
                      onClick={() => newInputRef.current?.click()}
                      className={`border border-dashed rounded-2xl p-4 flex flex-col items-center justify-center gap-3 cursor-pointer transition-all mx-auto aspect-square w-64 max-w-full shadow-sm hover:shadow ${
                        newPreview 
                          ? 'border-slate-300 bg-white' 
                          : 'border-slate-200 hover:border-slate-300 bg-slate-50/40 hover:bg-slate-50/80'
                      }`}
                    >
                      {newPreview ? (
                        <div className="relative w-full h-full">
                          <img src={newPreview} className="w-full h-full object-contain rounded-xl" alt="T2 preview" />
                          <div className="absolute inset-0 bg-slate-950/40 opacity-0 hover:opacity-100 transition-opacity flex items-center justify-center rounded-xl">
                            <span className="text-white text-xs font-bold bg-slate-900/90 px-3 py-1.5 rounded-lg">Change Image</span>
                          </div>
                        </div>
                      ) : (
                        <>
                          <div className="w-12 h-12 rounded-full bg-slate-100 flex items-center justify-center">
                            <Upload className="w-5 h-5 text-slate-500" />
                          </div>
                          <div className="text-center">
                            <span className="text-sm font-semibold text-slate-700 block">Upload T2 Image</span>
                            <span className="text-[10px] text-slate-400">JPG or PNG</span>
                          </div>
                        </>
                      )}
                      <input 
                        type="file" 
                        ref={newInputRef} 
                        onChange={handleNewUpload} 
                        className="hidden" 
                        accept="image/*" 
                      />
                    </div>
                  </div>
                </div>

                <div className="mt-8 flex justify-center">
                  <button
                    onClick={triggerChangeDetection}
                    disabled={detectingChange || (!oldImage && !oldSampleUrl) || (!newImage && !newSampleUrl)}
                    className="px-8 py-3 bg-gradient-to-r from-sky-600 to-emerald-600 hover:from-sky-500 hover:to-emerald-500 text-white font-bold rounded-xl shadow-md hover:shadow-lg disabled:opacity-50 disabled:cursor-not-allowed flex items-center gap-2 transition-all transform active:scale-95"
                  >
                    {detectingChange ? (
                      <>
                        <RefreshCw className="w-4 h-4 animate-spin" />
                        Running CNN Inference...
                      </>
                    ) : (
                      <>
                        <Map className="w-4 h-4" />
                        Compare Multi-Temporal Images
                      </>
                    )}
                  </button>
                </div>
              </div>

              {/* Results Section */}
              {changeResult && (
                <div className="bg-white border border-slate-200 rounded-3xl p-8 space-y-8 animate-slideUp shadow-sm">
                  <div className="flex items-center justify-between border-b border-slate-200 pb-4">
                    <div>
                      <h4 className="text-lg font-bold text-slate-900">Detection Assessment</h4>
                      <p className="text-xs text-slate-400 font-mono">Event database record: #{changeResult.id || 'N/A'}</p>
                    </div>
                    <span className={`px-4 py-1.5 rounded-full text-xs font-bold tracking-widest font-mono shadow-sm border ${
                      changeResult.change_detected 
                        ? 'bg-red-50 border-red-200 text-red-600' 
                        : 'bg-emerald-50 border-emerald-200 text-emerald-600'
                    }`}>
                      {changeResult.change_detected ? 'CHANGE DETECTED' : 'STABLE LAND COVER'}
                    </span>
                  </div>

                  <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
                    {/* Before Info */}
                    <div className="bg-slate-50/50 border border-slate-100 p-6 rounded-2xl flex flex-col justify-between">
                      <div>
                        <span className="text-[10px] text-slate-400 uppercase tracking-widest font-mono block">T1 Classification</span>
                        <h3 className="text-2xl font-extrabold text-slate-800 mt-1">{changeResult.old_class}</h3>
                        <p className="text-xs text-sky-600 font-mono mt-1">Confidence: {changeResult.old_confidence}%</p>
                      </div>
                      <div className="mt-4 border-t border-slate-200/80 pt-3">
                        <span className="text-[10px] text-slate-400 uppercase tracking-widest block font-mono">T1 Image Preview</span>
                        <div className="mt-2 w-full h-32 rounded-lg overflow-hidden border border-slate-200">
                          <img src={`${API_BASE}${changeResult.old_image_url}`} className="w-full h-full object-contain mx-auto" alt="Old State" />
                        </div>
                      </div>
                    </div>

                    {/* Risk progress circle */}
                    <div className="bg-slate-50/50 border border-slate-100 p-6 rounded-2xl flex flex-col items-center justify-center text-center">
                      <span className="text-[10px] text-slate-400 uppercase tracking-widest font-mono block mb-2">Environmental Risk Score</span>
                      <div className="relative w-24 h-24 flex items-center justify-center">
                        <svg className="w-full h-full transform -rotate-90">
                          <circle cx="48" cy="48" r="40" stroke="#f1f5f9" strokeWidth="8" fill="transparent" />
                          <circle 
                            cx="48" 
                            cy="48" 
                            r="40" 
                            stroke={changeResult.risk_score > 75 ? "#ef4444" : changeResult.risk_score > 40 ? "#f97316" : "#10b981"} 
                            strokeWidth="8" 
                            fill="transparent" 
                            strokeDasharray={251.2}
                            strokeDashoffset={251.2 - (251.2 * changeResult.risk_score) / 100}
                            className="transition-all duration-1000"
                          />
                        </svg>
                        <span className="absolute text-xl font-black font-mono text-slate-800">{changeResult.risk_score}%</span>
                      </div>
                      <p className="text-[10px] text-slate-500 uppercase tracking-wider font-mono mt-3">
                        {changeResult.risk_score > 75 ? "CRITICAL RISK" : changeResult.risk_score > 40 ? "MODERATE RISK" : "MINIMAL RISK"}
                      </p>
                    </div>

                    {/* After Info */}
                    <div className="bg-slate-50/50 border border-slate-100 p-6 rounded-2xl flex flex-col justify-between">
                      <div>
                        <span className="text-[10px] text-slate-400 uppercase tracking-widest font-mono block">T2 Classification</span>
                        <h3 className="text-2xl font-extrabold text-slate-800 mt-1">{changeResult.new_class}</h3>
                        <p className="text-xs text-sky-600 font-mono mt-1">Confidence: {changeResult.new_confidence}%</p>
                      </div>
                      <div className="mt-4 border-t border-slate-200/80 pt-3">
                        <span className="text-[10px] text-slate-400 uppercase tracking-widest block font-mono">T2 Image Preview</span>
                        <div className="mt-2 w-full h-32 rounded-lg overflow-hidden border border-slate-200">
                          <img src={`${API_BASE}${changeResult.new_image_url}`} className="w-full h-full object-contain mx-auto" alt="New State" />
                        </div>
                      </div>
                    </div>
                  </div>

                  {/* Ecological analysis panel */}
                  <div className="bg-blue-50/40 border border-blue-100 rounded-2xl p-6">
                    <h5 className="text-sm font-bold text-blue-900 uppercase tracking-wider mb-2 flex items-center gap-2">
                      <Info className="w-4 h-4 text-blue-700" />
                      Analytical & Ecological Assessment
                    </h5>
                    <p className="text-xs text-blue-800 leading-relaxed font-sans">
                      {getEcologicalExplanation(changeResult.old_class, changeResult.new_class)}
                    </p>
                  </div>

                  {/* Spatial Analytics Visualization Panel */}
                  <div className="bg-slate-50 border border-slate-200 rounded-2xl p-6 space-y-4">
                    <div className="flex items-center justify-between border-b border-slate-200 pb-3">
                      <h5 className="text-sm font-bold text-slate-700 uppercase tracking-wider flex items-center gap-2">
                        <Layers className="w-4 h-4 text-sky-600" />
                        Advanced Spatial Analysis Views
                      </h5>

                      <div className="flex bg-slate-200/70 p-1 rounded-xl gap-1 text-[11px] font-semibold text-slate-600">
                        {[
                          { id: 'saliency', label: 'CNN Explainability' },
                          { id: 'ndvi', label: 'NDVI Vegetation Health' },
                          { id: 'mask', label: 'Pixel Difference Mask' }
                        ].map(subTab => (
                          <button
                            key={subTab.id}
                            onClick={() => setVizTab(subTab.id)}
                            className={`px-3 py-1 rounded-lg transition-all ${
                              vizTab === subTab.id ? 'bg-white text-slate-900 shadow' : 'hover:text-slate-800'
                            }`}
                          >
                            {subTab.label}
                          </button>
                        ))}
                      </div>
                    </div>

                    {/* Viz Content */}
                    {vizTab === 'saliency' && (
                      <div className="space-y-2 animate-fadeIn">
                        <p className="text-xs text-slate-500 mb-4">Grad-CAM saliency heatmaps show the exact pixel patterns of interest that drove the CNN's categorization decisions.</p>
                        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                          <div className="space-y-1">
                            <span className="text-[10px] text-slate-400 font-mono uppercase block">T1 CNN Focus (Before)</span>
                            <div className="relative rounded-xl overflow-hidden border border-slate-200 aspect-square h-44 flex items-center justify-center bg-white shadow-sm mx-auto">
                              <img src={`${API_BASE}${changeResult.old_heatmap_url}`} className="h-full w-full object-contain" alt="Old state Grad CAM" />
                            </div>
                          </div>
                          <div className="space-y-1">
                            <span className="text-[10px] text-slate-400 font-mono uppercase block">T2 CNN Focus (After)</span>
                            <div className="relative rounded-xl overflow-hidden border border-slate-200 aspect-square h-44 flex items-center justify-center bg-white shadow-sm mx-auto">
                              <img src={`${API_BASE}${changeResult.new_heatmap_url}`} className="h-full w-full object-contain" alt="New state Grad CAM" />
                            </div>
                          </div>
                        </div>
                      </div>
                    )}

                    {vizTab === 'ndvi' && (
                      <div className="space-y-2 animate-fadeIn">
                        <p className="text-xs text-slate-500 mb-4 flex items-center gap-1.5">
                          <span>Simulated **NDVI (Normalized Difference Vegetation Index)** mapping. **Green** representing thick vegetative canopy, transitioning to **yellow/brown** indicating soil, buildings, or water.</span>
                        </p>
                        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                          <div className="space-y-1">
                            <span className="text-[10px] text-slate-400 font-mono uppercase block">T1 Vegetation Health (Before)</span>
                            <div className="relative rounded-xl overflow-hidden border border-slate-200 aspect-square h-44 flex items-center justify-center bg-white shadow-sm mx-auto">
                              <img src={`${API_BASE}${changeResult.old_ndvi_url}`} className="h-full w-full object-contain" alt="Old NDVI map" />
                            </div>
                          </div>
                          <div className="space-y-1">
                            <span className="text-[10px] text-slate-400 font-mono uppercase block">T2 Vegetation Health (After)</span>
                            <div className="relative rounded-xl overflow-hidden border border-slate-200 aspect-square h-44 flex items-center justify-center bg-white shadow-sm mx-auto">
                              <img src={`${API_BASE}${changeResult.new_ndvi_url}`} className="h-full w-full object-contain" alt="New NDVI map" />
                            </div>
                          </div>
                        </div>
                      </div>
                    )}

                    {vizTab === 'mask' && (
                      <div className="space-y-2 animate-fadeIn flex flex-col items-center justify-center">
                        <p className="text-xs text-slate-500 text-center mb-4">Difference mask overlaid in **red** highlights the physical areas that experienced changes between the two intervals.</p>
                        <div className="relative rounded-xl overflow-hidden border border-slate-200 aspect-square h-52 flex items-center justify-center bg-white shadow-sm mx-auto">
                          <img src={`${API_BASE}${changeResult.change_mask_url}`} className="h-full w-full object-contain" alt="Visual difference mask" />
                        </div>
                      </div>
                    )}

                  </div>

                  <div className="flex justify-end gap-3 pt-2">
                    <button
                      onClick={() => {
                        setOldImage(null);
                        setOldPreview(null);
                        setOldSampleUrl(null);
                        setNewImage(null);
                        setNewPreview(null);
                        setNewSampleUrl(null);
                        setChangeResult(null);
                      }}
                      className="px-4 py-2 border border-slate-200 hover:bg-slate-50 text-slate-600 rounded-lg text-sm font-semibold transition-all"
                    >
                      Clear Detector
                    </button>
                    <a
                      href={`${API_BASE}/download_report/${changeResult.id}`}
                      target="_blank"
                      rel="noreferrer"
                      className="px-5 py-2 bg-sky-600 hover:bg-sky-500 text-white font-bold rounded-lg text-sm transition-all flex items-center gap-2 shadow"
                    >
                      <Download className="w-4 h-4" />
                      Download PDF Report
                    </a>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* AUTOENCODER TAB */}
          {activeTab === 'autoencoder' && (
            <div className="space-y-8 animate-fadeIn">
              {/* Clickable Quick-Load Samples */}
              {samples.length > 0 && (
                <div className="bg-white border border-slate-200 rounded-3xl p-6 shadow-sm space-y-3">
                  <div className="flex items-center gap-2">
                    <Layers className="w-4 h-4 text-sky-600" />
                    <h4 className="text-xs font-bold text-slate-700 uppercase tracking-widest font-mono">Select a Demo Sample Image</h4>
                  </div>
                  <p className="text-xs text-slate-400">Click a sample below to load it into the autoencoder restoration frame instantly.</p>
                  
                  <div className="flex gap-2 overflow-x-auto pb-2 scrollbar-thin">
                    {samples.slice(0, 10).map((sample, idx) => (
                      <div 
                        key={idx} 
                        onClick={() => selectSampleForAe(sample)}
                        className={`flex-shrink-0 p-1.5 rounded-xl border cursor-pointer transition-all ${
                          aeSampleUrl === sample.url ? 'border-sky-500 bg-sky-50/40' : 'border-slate-200 bg-slate-50 hover:border-slate-300'
                        }`}
                      >
                        <img 
                          src={`${API_BASE}${sample.url}`} 
                          className="w-12 h-12 object-contain rounded-lg shadow-sm" 
                          alt={sample.name} 
                        />
                      </div>
                    ))}
                  </div>
                </div>
              )}

              <div className="bg-white border border-slate-200 rounded-3xl p-8 shadow-sm">
                <h3 className="text-xl font-extrabold text-slate-900 mb-2">Convolutional Autoencoder (Image Restoration)</h3>
                <p className="text-slate-500 text-sm mb-6">Upload a degraded satellite frame or choose a sample to reconstruct atmospheric cloud layers or sensor communication noise using a deep Autoencoder network.</p>

                <div className="grid grid-cols-1 md:grid-cols-3 gap-8 items-center">
                  
                  {/* Upload Card */}
                  <div className="space-y-3 md:col-span-1">
                    <label className="block text-xs font-bold text-sky-700 uppercase tracking-widest font-mono">Upload Input Frame</label>
                    <div 
                      onClick={() => autoencoderInputRef.current?.click()}
                      className={`border border-dashed rounded-2xl p-4 flex flex-col items-center justify-center gap-3 cursor-pointer transition-all aspect-square w-full shadow-sm hover:shadow ${
                        aePreview ? 'bg-white border-slate-300' : 'border-slate-200 bg-slate-50/40'
                      }`}
                    >
                      {aePreview ? (
                        <div className="relative w-full h-full">
                          <img src={aePreview} className="w-full h-full object-contain rounded-xl" alt="Input preview" />
                          <div className="absolute inset-0 bg-slate-950/40 opacity-0 hover:opacity-100 transition-opacity flex items-center justify-center rounded-xl">
                            <span className="text-white text-xs font-bold bg-slate-900/90 px-3 py-1.5 rounded-lg">Change Image</span>
                          </div>
                        </div>
                      ) : (
                        <>
                          <Upload className="w-8 h-8 text-slate-400" />
                          <span className="text-xs font-semibold text-slate-700">Choose Image</span>
                        </>
                      )}
                      <input 
                        type="file" 
                        ref={autoencoderInputRef} 
                        onChange={handleAeUpload} 
                        className="hidden" 
                        accept="image/*" 
                      />
                    </div>
                  </div>

                  {/* Mode & Controls */}
                  <div className="space-y-4 md:col-span-2">
                    <div>
                      <span className="block text-xs font-bold text-sky-700 uppercase tracking-widest font-mono mb-2">Restoration Mode</span>
                      <div className="flex gap-3">
                        <button
                          onClick={() => setAeDegradation('noise')}
                          className={`flex-1 py-2 px-4 rounded-xl text-xs font-semibold border transition-all ${
                            aeDegradation === 'noise' 
                              ? 'bg-slate-100 border-slate-300 text-slate-900 shadow-sm' 
                              : 'bg-white border-slate-200 text-slate-500 hover:text-slate-800'
                          }`}
                        >
                          Denoising Autoencoder
                        </button>
                        <button
                          onClick={() => setAeDegradation('haze')}
                          className={`flex-1 py-2 px-4 rounded-xl text-xs font-semibold border transition-all ${
                            aeDegradation === 'haze' 
                              ? 'bg-slate-100 border-slate-300 text-slate-900 shadow-sm' 
                              : 'bg-white border-slate-200 text-slate-500 hover:text-slate-800'
                          }`}
                        >
                          Atmospheric De-hazing
                        </button>
                      </div>
                    </div>

                    <div className="pt-2">
                      <button
                        onClick={triggerRestoration}
                        disabled={restoringImage || (!aeImage && !aeSampleUrl)}
                        className="w-full py-3 bg-gradient-to-r from-sky-600 to-emerald-600 hover:from-sky-500 hover:to-emerald-500 text-white font-bold rounded-xl shadow-md transition-all disabled:opacity-50 flex items-center justify-center gap-2"
                      >
                        {restoringImage ? (
                          <>
                            <RefreshCw className="w-4 h-4 animate-spin" />
                            CNN Decoding...
                          </>
                        ) : (
                          <>
                            <Cpu className="w-4 h-4" />
                            Process via Autoencoder
                          </>
                        )}
                      </button>
                    </div>
                  </div>

                </div>
              </div>

              {/* Restoration Results panel */}
              {aeResult && (
                <div className="grid grid-cols-1 lg:grid-cols-3 gap-6 animate-slideUp">
                  
                  {/* Visuals */}
                  <div className="bg-white border border-slate-200 rounded-3xl p-6 shadow-sm lg:col-span-2 space-y-4">
                    <h4 className="text-sm font-bold text-slate-700 uppercase tracking-wider border-b border-slate-100 pb-2">Reconstruction Stages</h4>
                    <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-center">
                      <div className="space-y-1">
                        <span className="text-[10px] text-slate-400 font-mono uppercase block">Original (Clean)</span>
                        <div className="rounded-xl overflow-hidden border border-slate-200 aspect-square h-32 flex items-center justify-center bg-slate-50 mx-auto shadow-inner">
                          <img src={`${API_BASE}${aeResult.original_url}`} className="h-full w-full object-contain" alt="Original" />
                        </div>
                      </div>
                      
                      <div className="space-y-1">
                        <span className="text-[10px] text-slate-400 font-mono uppercase block">Degraded (Input)</span>
                        <div className="rounded-xl overflow-hidden border border-slate-200 aspect-square h-32 flex items-center justify-center bg-slate-50 mx-auto shadow-inner">
                          <img src={`${API_BASE}${aeResult.degraded_url}`} className="h-full w-full object-contain" alt="Degraded" />
                        </div>
                      </div>

                      <div className="space-y-1">
                        <span className="text-[10px] text-slate-400 font-mono uppercase block">Restored (Output)</span>
                        <div className="rounded-xl overflow-hidden border border-slate-200 aspect-square h-32 flex items-center justify-center bg-slate-50 mx-auto shadow-inner">
                          <img src={`${API_BASE}${aeResult.restored_url}`} className="h-full w-full object-contain" alt="Restored" />
                        </div>
                      </div>
                    </div>
                  </div>

                  {/* Autoencoder Network Layers list */}
                  <div className="bg-white border border-slate-200 rounded-3xl p-6 shadow-sm flex flex-col justify-between">
                    <div>
                      <h4 className="text-sm font-bold text-slate-700 uppercase tracking-wider border-b border-slate-100 pb-2 mb-3">Model Architecture</h4>
                      <div className="space-y-2 max-h-[180px] overflow-y-auto pr-1">
                        {aeResult.autoencoder_layers.map((layer, index) => (
                          <div key={index} className="flex justify-between items-center text-[10px] p-1.5 rounded-lg bg-slate-50 border border-slate-100 font-mono">
                            <span className="text-slate-700 font-semibold truncate max-w-[120px]">{layer.name}</span>
                            <span className="text-sky-700">{layer.shape}</span>
                          </div>
                        ))}
                      </div>
                    </div>
                    <div className="text-[10px] text-slate-400 italic pt-3 border-t border-slate-100 mt-2">
                      An encoder-decoder model compresses features into a low-dimensional bottleneck representation before decoding.
                    </div>
                  </div>

                </div>
              )}
            </div>
          )}

          {/* HISTORY TAB */}
          {activeTab === 'history' && (
            <div className="space-y-6 animate-fadeIn">
              
              {/* Search & Filter Header */}
              <div className="bg-white border border-slate-200 p-4 rounded-2xl flex flex-col md:flex-row gap-4 items-center justify-between shadow-sm">
                <div className="relative w-full md:w-96">
                  <Search className="w-4 h-4 absolute left-3 top-3 text-slate-400" />
                  <input
                    type="text"
                    placeholder="Search by file name or impact..."
                    value={searchQuery}
                    onChange={(e) => setSearchQuery(e.target.value)}
                    className="w-full bg-slate-50 border border-slate-200 focus:border-slate-300 rounded-xl py-2 pl-10 pr-4 text-sm text-slate-700 placeholder-slate-400 focus:outline-none transition-all"
                  />
                </div>

                <div className="flex items-center gap-3 w-full md:w-auto justify-end">
                  <Filter className="w-4 h-4 text-slate-400" />
                  <select
                    value={classFilter}
                    onChange={(e) => setClassFilter(e.target.value)}
                    className="bg-slate-50 border border-slate-200 focus:border-slate-300 rounded-xl py-2 px-4 text-sm text-slate-700 focus:outline-none transition-all"
                  >
                    <option value="">All Land Classes</option>
                    {CLASSES.map(cls => (
                      <option key={cls} value={cls}>{cls}</option>
                    ))}
                  </select>
                </div>
              </div>

              {/* History Grid */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                {filteredHistory.map(item => (
                  <div key={item.id} className="bg-white border border-slate-200 hover:border-slate-300 rounded-2xl p-6 flex flex-col justify-between transition-all shadow-sm group">
                    <div>
                      <div className="flex items-center justify-between border-b border-slate-100 pb-3 mb-4">
                        <span className="text-xs text-slate-400 font-mono">{new Date(item.timestamp).toLocaleString()}</span>
                        <div className="flex gap-2">
                          <span className="px-2 py-0.5 rounded text-[10px] font-mono bg-purple-50 text-purple-700 border border-purple-200">
                            Risk: {item.risk_score}%
                          </span>
                          <span className={`px-2 py-0.5 rounded text-[10px] font-mono ${
                            item.change_detected ? 'bg-red-50 text-red-600 border border-red-200' : 'bg-slate-100 text-slate-500'
                          }`}>
                            {item.change_detected ? 'CHANGED' : 'STABLE'}
                          </span>
                        </div>
                      </div>

                      <div className="grid grid-cols-3 gap-3 mb-4 text-center">
                        <div>
                          <span className="text-[10px] text-slate-400 font-mono block">T1 Class</span>
                          <span className="font-semibold text-slate-800 text-xs block truncate">{item.old_class}</span>
                          <div className="mt-1 h-16 w-16 rounded overflow-hidden border border-slate-200 bg-slate-50 mx-auto">
                            <img src={`${API_BASE}${item.old_image_url}`} className="w-full h-full object-contain" alt="T1" />
                          </div>
                        </div>

                        <div>
                          <span className="text-[10px] text-slate-400 font-mono block">T2 Class</span>
                          <span className="font-semibold text-slate-800 text-xs block truncate">{item.new_class}</span>
                          <div className="mt-1 h-16 w-16 rounded overflow-hidden border border-slate-200 bg-slate-50 mx-auto">
                            <img src={`${API_BASE}${item.new_image_url}`} className="w-full h-full object-contain" alt="T2" />
                          </div>
                        </div>

                        <div>
                          <span className="text-[10px] text-slate-400 font-mono block">Change Mask</span>
                          <span className="font-semibold text-slate-800 text-xs block truncate">Difference</span>
                          <div className="mt-1 h-16 w-16 rounded overflow-hidden border border-slate-200 bg-slate-50 mx-auto">
                            <img src={`${API_BASE}${item.change_mask_url}`} className="w-full h-full object-contain" alt="Mask" />
                          </div>
                        </div>
                      </div>

                      <div className="bg-slate-50 border border-slate-100 rounded-lg p-3 mt-2 mb-4">
                        <span className="text-[10px] text-slate-400 uppercase tracking-widest font-mono block">Environmental Impact</span>
                        <p className="text-xs font-semibold text-slate-700 mt-1">{item.impact}</p>
                      </div>
                    </div>

                    <div className="flex justify-between items-center pt-2 border-t border-slate-100">
                      <button
                        onClick={() => handleDeleteEvent(item.id)}
                        className="text-red-600 hover:text-red-500 p-2 rounded hover:bg-red-50 transition-all"
                        title="Delete record"
                      >
                        <Trash2 className="w-4 h-4" />
                      </button>

                      <a
                        href={`${API_BASE}/download_report/${item.id}`}
                        target="_blank"
                        rel="noreferrer"
                        className="flex items-center gap-1.5 px-3 py-1.5 bg-slate-100 hover:bg-slate-200 text-slate-700 rounded-lg text-xs font-semibold transition-all border border-slate-200"
                      >
                        <FileText className="w-3.5 h-3.5" />
                        Download Report
                      </a>
                    </div>
                  </div>
                ))}
              </div>

              {filteredHistory.length === 0 && (
                <div className="bg-white border border-slate-200 rounded-2xl p-12 text-center text-slate-400 shadow-sm">
                  No records match your search filter criteria.
                </div>
              )}

            </div>
          )}

        </main>

        {/* Footer */}
        <footer className="border-t border-slate-200 bg-white text-slate-400 text-xs py-6 text-center shadow-inner">
          <p>© 2026 GeoVision Satellite Change Detection Lab. Powered by CNN Deep Learning Architectures.</p>
        </footer>

      </div>
    </div>
  );
}

export default App;
