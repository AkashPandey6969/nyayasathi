import React, { useState, useRef, useEffect } from 'react';
import { 
  Scale, 
  Globe, 
  Send, 
  BookOpen, 
  CheckCircle2, 
  AlertTriangle, 
  Plus,
  MessageSquare,
  Copy,
  Check,
  ThumbsUp,
  ThumbsDown,
  PanelLeftClose,
  PanelLeftOpen,
  ArrowRight,
  ShieldCheck,
  Trash2,
  Download,
  Activity,
  Mic,
  MicOff,
  FileText,
  Clock,
  Compass,
  Printer,
  X,
  Volume2,
  Square
} from 'lucide-react';

const TRANSLATIONS = {
  ne: {
    appTitle: "न्यायसाथी",
    appSubtitle: "नेपालको कानुनी सहायक",
    newChat: "नयाँ कुराकानी",
    historyTitle: "पछिल्ला कुराकानीहरू",
    noHistory: "कुनै इतिहास छैन",
    clearHistory: "इतिहास मेटाउनुहोस्",
    langToggle: "English",
    domainLabel: "क्षेत्र:",
    domains: {
      auto: "✨ स्वतः पहिचान",
      criminal: "⚖️ फौजदारी",
      family: "👨‍👩‍👧 देवानी/पारिवारिक",
      land: "🌾 भूमिसम्बन्धी"
    },
    welcomeTitle: "नेपालको कानुन सम्बन्धी के जानकारी चाहिन्छ?",
    welcomeSubtitle: "मुलुकी अपराध संहिता, देवानी संहिता र भूमिसम्बन्धी ऐनका प्रमाणित दफाहरूमा आधारित भरपर्दो परामर्श।",
    sampleQuestions: [
      { q: "चोरीको कसूरमा के कस्तो सजाय हुन्छ?", domain: "criminal" },
      { q: "पति र पत्नी बीच सम्बन्धविच्छेद गर्ने कानुनी प्रक्रिया के हो?", domain: "family" },
      { q: "मोही हक टुट्ने भएमा के व्यवस्था छ?", domain: "land" },
      { q: "ठगीको कसूर र सजाय सम्बन्धी कानुन के छ?", domain: "criminal" }
    ],
    inputPlaceholder: "आफ्नो कानुनी जिज्ञासा सोध्नुहोस्... (Enter थिचेर पठाउनुहोस् वा बोलेर सोध्नुहोस्)",
    citationsTitle: "प्रमाणित कानुनी दफाहरू (Verified Citations)",
    relevanceLabel: "सम्बन्धितता:",
    guardPassed: "प्रमाणित",
    driftWarning: "चेतावनी: उत्तर मूल कानुनी पाठभन्दा केही फरक हुन सक्छ।",
    searchingStatus: "नेपाल कानुनको दफा र अनुसूचीहरू खोज्दै...",
    copied: "कपी भयो!",
    copy: "कपी",
    thanksFeedback: "प्रतिक्रिया सुरक्षित भयो!",
    submitFeedback: "पेश गर्नुहोस्",
    cancelFeedback: "रद्द गर्नुहोस्",
    feedbackPlaceholder: "कुनै टिप्पणी भए यहाँ लेख्नुहोस् (ऐच्छिक)...",
    exportChat: "डाउनलोड",
    voiceInput: "बोलेर सोध्नुहोस् (Voice Input)",
    listening: "सुन्दैछ... रोक्न थिच्नुहोस्",
    proceduralTitle: "कारबाही प्रक्रिया तथा हदम्याद (Procedural Roadmap)",
    limitationLabel: "हदम्याद:",
    authorityLabel: "सम्बन्धित निकाय:",
    docsLabel: "आवश्यक प्रमाण तथा कागजातहरू:",
    stepsLabel: "प्रक्रियागत चरणहरू:",
    generateDraft: "उजुरी / निवेदन ढाँचा तयार गर्नुहोस्",
    draftModalTitle: "प्रमाणित कानुनी मस्यौदा (Legal Petition Draft)",
    copyDraft: "ढाँचा कपी गर्नुहोस्",
    printDraft: "प्रिन्ट / डाउनलोड",
    closeModal: "बन्द गर्नुहोस्",
    domainMismatchTitle: "तपाईँले अर्को क्षेत्र छान्नुभएको छ:",
    domainMismatchBody: "यो प्रश्न सम्भवतः फरक कानुनी क्षेत्रसँग सम्बन्धित देखिन्छ।",
    switchToDomain: "क्षेत्रमा सरेर पुनः सोध्नुहोस्",
    tryAutoRetry: "स्वतः पहिचान (Auto) बाट पुनः प्रयास गर्नुहोस्",
    disclaimer: "न्यायसाथी नेपालको आधिकारिक ऐन र दफामा आधारित छ। यो कानुन व्यवसायीको औपचारिक सल्लाहको विकल्प होइन।",
    errorConnecting: "ब्याकइन्ड सर्भरसँग सम्पर्क हुन सकेन। कृपया 'python -m uvicorn backend.app:app' चालु रहेको सुनिश्चित गर्नुहोस्।"
  },
  en: {
    appTitle: "NyayaSathi",
    appSubtitle: "Nepalese Legal AI Assistant",
    newChat: "New Chat",
    historyTitle: "Recent Chats",
    noHistory: "No chat history yet",
    clearHistory: "Clear History",
    langToggle: "नेपाली",
    domainLabel: "Domain:",
    domains: {
      auto: "✨ Auto Detect",
      criminal: "⚖️ Criminal",
      family: "👨‍👩‍👧 Family/Civil",
      land: "🌾 Land Law"
    },
    welcomeTitle: "How can I help you with Nepalese Law?",
    welcomeSubtitle: "Grounded directly in the Criminal Code, Civil Code, and Land Acts with zero hallucinated citations.",
    sampleQuestions: [
      { q: "What is the legal punishment for theft?", domain: "criminal" },
      { q: "What are the legal grounds for divorce in Nepal?", domain: "family" },
      { q: "What happens when tenancy (Mohiyani) rights are severed?", domain: "land" },
      { q: "What is the penalty for fraud and cheating?", domain: "criminal" }
    ],
    inputPlaceholder: "Ask a legal question... (Press Enter to send or click Mic to speak)",
    citationsTitle: "Verified Statutory Citations",
    relevanceLabel: "Relevance:",
    guardPassed: "Verified",
    driftWarning: "Notice: Answer may have slight semantic drift from original context.",
    searchingStatus: "Searching statutory database and section codes...",
    copied: "Copied!",
    copy: "Copy",
    thanksFeedback: "Feedback recorded!",
    submitFeedback: "Submit",
    cancelFeedback: "Cancel",
    feedbackPlaceholder: "Optional comment on legal accuracy...",
    exportChat: "Export",
    voiceInput: "Voice Input (Speech-to-Text)",
    listening: "Listening... Click to stop",
    proceduralTitle: "Actionable Procedural Roadmap & Limitations",
    limitationLabel: "Statute of Limitations:",
    authorityLabel: "Competent Authority:",
    docsLabel: "Required Proof & Documents:",
    stepsLabel: "Procedural Action Steps:",
    generateDraft: "Generate Legal Petition / FIR",
    draftModalTitle: "Statutory Legal Petition Draft",
    copyDraft: "Copy Draft",
    printDraft: "Print / Save PDF",
    closeModal: "Close",
    domainMismatchTitle: "Suggested domain:",
    domainMismatchBody: "This question appears to belong to a different legal domain than the one you selected.",
    switchToDomain: "Switch & Re-ask",
    tryAutoRetry: "Retry with Auto Detect",
    disclaimer: "NyayaSathi is grounded in official Nepalese statutes. Not a substitute for formal advice from an advocate.",
    errorConnecting: "Could not connect to backend server. Make sure FastAPI is running on port 8000."
  }
};

const API_BASE = (typeof window !== 'undefined' && window.location.port === '5173')
  ? 'http://localhost:8000'
  : '';

export default function App() {
  const [lang, setLang] = useState('ne');
  const [selectedDomain, setSelectedDomain] = useState('auto');
  const [messages, setMessages] = useState([]);
  const [inputQuery, setInputQuery] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [copiedId, setCopiedId] = useState(null);
  const [translatingIds, setTranslatingIds] = useState({});
  const [speakingId, setSpeakingId] = useState(null);
  
  // Phase 8: Voice Input state
  const [isListening, setIsListening] = useState(false);
  const recognitionRef = useRef(null);

  // Phase 8: Petition Draft Modal state
  const [draftModalOpen, setDraftModalOpen] = useState(false);
  const [activeDraft, setActiveDraft] = useState(null);
  const [isGeneratingDraft, setIsGeneratingDraft] = useState(false);
  const [draftCopied, setDraftCopied] = useState(false);

  // Feedback states
  const [activeFeedbackQueryId, setActiveFeedbackQueryId] = useState(null);
  const [feedbackRating, setFeedbackRating] = useState(null);
  const [feedbackComment, setFeedbackComment] = useState('');
  const [feedbackGiven, setFeedbackGiven] = useState({});

  // Health and Sessions
  const [systemStats, setSystemStats] = useState({ total_chunks: 2423, status: 'healthy' });
  const [sessions, setSessions] = useState(() => {
    try {
      const saved = localStorage.getItem('nyayasathi_sessions');
      return saved ? JSON.parse(saved) : [];
    } catch {
      return [];
    }
  });
  const [currentSessionId, setCurrentSessionId] = useState(() => 'sess_' + Math.random().toString(36).substring(2, 9));

  const chatBottomRef = useRef(null);
  const textareaRef = useRef(null);
  const t = TRANSLATIONS[lang];

  useEffect(() => {
    chatBottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, isLoading]);

  useEffect(() => {
    localStorage.setItem('nyayasathi_sessions', JSON.stringify(sessions));
  }, [sessions]);

  // Initial Health Check
  useEffect(() => {
    fetch(`${API_BASE}/api/health`)
      .then(res => res.json())
      .then(data => {
        if (data.chroma_collections) {
          const total = Object.values(data.chroma_collections)
            .filter(v => typeof v === 'number')
            .reduce((a, b) => a + b, 0);
          setSystemStats({ total_chunks: total || 2423, status: 'healthy' });
        }
      })
      .catch(() => {
        setSystemStats(prev => ({ ...prev, status: 'offline' }));
      });
  }, []);

  const toggleLanguage = () => {
    setLang(prev => (prev === 'ne' ? 'en' : 'ne'));
  };

  // Phase 8: Toggle Speech-to-Text Recognition
  const toggleSpeechRecognition = () => {
    if (isListening) {
      if (recognitionRef.current) recognitionRef.current.stop();
      setIsListening(false);
      return;
    }

    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) {
      alert(lang === 'ne' 
        ? "तपाईँको ब्राउजरमा भ्वाइस इनपुट उपलब्ध छैन। कृपया Google Chrome वा Microsoft Edge प्रयोग गर्नुहोस्।" 
        : "Speech recognition is not supported in this browser. Please use Chrome or Edge.");
      return;
    }

    const recognition = new SpeechRecognition();
    recognitionRef.current = recognition;
    recognition.lang = lang === 'ne' ? 'ne-NP' : 'en-US';
    recognition.continuous = false;
    recognition.interimResults = true;

    recognition.onstart = () => {
      setIsListening(true);
    };

    recognition.onresult = (event) => {
      const transcript = Array.from(event.results)
        .map(result => result[0].transcript)
        .join('');
      setInputQuery(transcript);
    };

    recognition.onerror = (event) => {
      console.warn("Speech recognition notice:", event.error);
      setIsListening(false);
    };

    recognition.onend = () => {
      setIsListening(false);
    };

    recognition.start();
  };

  // Phase 8: Open Draft Modal and Fetch Generated Draft
  const handleOpenDraftModal = async (msg) => {
    setDraftModalOpen(true);
    setIsGeneratingDraft(true);
    setActiveDraft(null);
    setDraftCopied(false);

    try {
      const res = await fetch(`${API_BASE}/api/generate_draft`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          query: msg.userQuery || msg.content,
          domain: msg.domain || 'auto',
          citations: msg.citations || [],
          draft_type: msg.domain === 'criminal' ? 'fir' : 'ward_petition'
        })
      });

      if (res.ok) {
        const data = await res.json();
        setActiveDraft(data);
      } else {
        throw new Error("Failed to generate draft");
      }
    } catch (err) {
      console.error("Draft generation error:", err);
    } finally {
      setIsGeneratingDraft(false);
    }
  };

  const handleCopyDraft = () => {
    if (!activeDraft?.draft_text) return;
    navigator.clipboard.writeText(activeDraft.draft_text);
    setDraftCopied(true);
    setTimeout(() => setDraftCopied(false), 2000);
  };

  const handlePrintDraft = () => {
    if (!activeDraft?.draft_text) return;
    const printWindow = window.open('', '_blank');
    if (!printWindow) return;
    printWindow.document.write(`
      <html>
        <head>
          <title>${activeDraft.draft_title}</title>
          <style>
            body { font-family: 'Noto Sans Devanagari', -apple-system, sans-serif; padding: 40px; line-height: 1.8; color: #111; }
            h2 { text-align: center; margin-bottom: 24px; border-bottom: 2px solid #333; padding-bottom: 10px; }
            pre { white-space: pre-wrap; font-family: inherit; font-size: 14px; }
          </style>
        </head>
        <body>
          <h2>${activeDraft.draft_title}</h2>
          <pre>${activeDraft.draft_text}</pre>
        </body>
      </html>
    `);
    printWindow.document.close();
    printWindow.focus();
    setTimeout(() => {
      printWindow.print();
    }, 250);
  };

  const startNewChat = () => {
    const newId = 'sess_' + Math.random().toString(36).substring(2, 9);
    setCurrentSessionId(newId);
    setMessages([]);
    setInputQuery('');
    setActiveFeedbackQueryId(null);
    if (textareaRef.current) textareaRef.current.focus();
  };

  const loadSessionHistory = async (sessionId) => {
    setCurrentSessionId(sessionId);
    setActiveFeedbackQueryId(null);
    try {
      const res = await fetch(`${API_BASE}/api/history/${sessionId}`);
      if (res.ok) {
        const data = await res.json();
        const loadedMessages = [];
        (data.messages || []).forEach(m => {
          loadedMessages.push({
            id: `u_${m.query_id}`,
            role: 'user',
            content: m.query
          });
          loadedMessages.push({
            id: m.query_id,
            role: 'assistant',
            content: m.answer,
            domain: m.domain,
            citations: m.citations || [],
            proceduralGuide: m.procedural_guide,
            userQuery: m.query,
            queryId: m.query_id
          });
        });
        setMessages(loadedMessages);
      }
    } catch (err) {
      console.error("Could not load session history:", err);
    }
  };

  const deleteSession = (e, sessionId) => {
    e.stopPropagation();
    const updated = sessions.filter(s => s.id !== sessionId);
    setSessions(updated);
    if (currentSessionId === sessionId) {
      startNewChat();
    }
  };

  const handleCopy = (text, id) => {
    navigator.clipboard.writeText(text);
    setCopiedId(id);
    setTimeout(() => setCopiedId(null), 2000);
  };

  const openFeedbackPrompt = (queryId, rating) => {
    if (feedbackGiven[queryId]) return;
    setActiveFeedbackQueryId(queryId);
    setFeedbackRating(rating);
    setFeedbackComment('');
  };

  const submitFeedback = async () => {
    if (!activeFeedbackQueryId) return;
    try {
      await fetch(`${API_BASE}/api/feedback`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          query_id: activeFeedbackQueryId,
          rating: feedbackRating,
          comment: feedbackComment.trim() || (feedbackRating === 1 ? "Positive evaluation" : "Negative evaluation")
        })
      });
      setFeedbackGiven(prev => ({ ...prev, [activeFeedbackQueryId]: feedbackRating }));
    } catch (e) {
      console.error("Feedback submission error:", e);
    } finally {
      setActiveFeedbackQueryId(null);
    }
  };

  const exportTranscript = () => {
    if (messages.length === 0) return;
    let transcript = `NyayaSathi Legal Consultation Transcript\nDate: ${new Date().toLocaleString()}\nSession: ${currentSessionId}\n\n=========================================\n\n`;
    messages.forEach(m => {
      if (m.role === 'user') {
        transcript += `[USER]: ${m.content}\n\n`;
      } else {
        transcript += `[NYAYASATHI ASSISTANT - Domain: ${m.domain || 'General'}]:\n${m.content}\n\n`;
        if (m.citations && m.citations.length > 0) {
          transcript += `Citations:\n`;
          m.citations.forEach(c => {
            transcript += ` - ${c.act_name} | ${c.chapter || ''} | ${c.section_number}\n`;
          });
          transcript += `\n`;
        }
        transcript += `-----------------------------------------\n\n`;
      }
    });

    const blob = new Blob([transcript], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `NyayaSathi_${currentSessionId}.txt`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const detectTextLang = (text) => {
    const s = text || '';
    const hasDev = /[\u0900-\u097F]/.test(s);
    const hasLat = /[a-zA-Z]/.test(s);
    return hasLat && !hasDev ? 'en' : 'ne';
  };

  const detectTranslateFollowup = (rawText) => {
    const q = (rawText || '').trim().toLowerCase();
    if (!q || q.length > 90) return null;
    const toNe = [
      /\b(?:translate|convert|say|explain|rewrite|put|write|give)\b.*\b(?:nepali|nepal|devanagari)\b/,
      /^(?:in\s+)?nepali(?:\s+please|\s+ma|\s+language)?[.?!]*$/,
      /\bnepali\s*ma\b/,
      /नेपाली(?:मा)?\s*(?:अनुवाद|भन|भन्नुहोस्|लेख|दिनुहोस्|उल्था)/,
      /^नेपालीमा[.?!।]*$/,
    ];
    if (toNe.some((re) => re.test(q))) return 'ne';
    const toEn = [
      /\b(?:translate|convert|say|explain|rewrite|put|write|give)\b.*\benglish\b/,
      /^(?:in\s+)?english(?:\s+please|\s+ma|\s+language)?[.?!]*$/,
      /\benglish\s*ma\b/,
      /अंग्रेजी(?:मा)?\s*(?:अनुवाद|भन|भन्नुहोस्|लेख|दिनुहोस्|उल्था)/,
      /अङ्ग्रेजी(?:मा)?\s*(?:अनुवाद|भन|भन्नुहोस्|लेख|दिनुहोस्|उल्था)/,
      /^(?:अंग्रेजी|अङ्ग्रेजी)मा[.?!।]*$/,
    ];
    if (toEn.some((re) => re.test(q))) return 'en';
    return null;
  };

  const handleSpeakMessage = (msg) => {
    if (typeof window === 'undefined' || !('speechSynthesis' in window)) return;
    const textToSpeak = msg.showingTranslated && msg.translatedContent ? msg.translatedContent : msg.content;
    if (!textToSpeak) return;

    if (speakingId === msg.id) {
      window.speechSynthesis.cancel();
      setSpeakingId(null);
      return;
    }

    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(textToSpeak);
    const textLang = detectTextLang(textToSpeak);
    utterance.lang = textLang === 'ne' ? 'ne-NP' : 'en-US';
    utterance.rate = 0.95;
    utterance.onend = () => setSpeakingId(null);
    utterance.onerror = () => setSpeakingId(null);
    setSpeakingId(msg.id);
    window.speechSynthesis.speak(utterance);
  };

  const handleTranslateMessage = async (msg) => {
    if (!msg || !msg.content || translatingIds[msg.id]) return;
    // Instant toggle if already translated
    if (msg.translatedContent) {
      setMessages(prev => prev.map(m =>
        m.id === msg.id ? { ...m, showingTranslated: !m.showingTranslated } : m
      ));
      return;
    }
    const srcLang = detectTextLang(msg.content);
    const targetLang = srcLang === 'en' ? 'ne' : 'en';
    setTranslatingIds(prev => ({ ...prev, [msg.id]: true }));
    try {
      const res = await fetch(`${API_BASE}/api/translate`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: msg.content, target_lang: targetLang })
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      setMessages(prev => prev.map(m =>
        m.id === msg.id
          ? {
              ...m,
              translatedContent: data.translated_text,
              translatedLang: data.target_lang,
              showingTranslated: true
            }
          : m
      ));
    } catch (err) {
      console.error('Translation error:', err);
    } finally {
      setTranslatingIds(prev => {
        const next = { ...prev };
        delete next[msg.id];
        return next;
      });
    }
  };

  const handleSend = async (queryOverride, domainOverride) => {
    const queryToSend = queryOverride || inputQuery;
    const domainToSend = domainOverride || selectedDomain;
    if (!queryToSend.trim() || isLoading) return;

    const userMessage = {
      id: Date.now(),
      role: 'user',
      content: queryToSend.trim()
    };

    // Detect follow-up translation request targeting the previous non-abstention assistant answer
    const targetTranslateLang = !queryOverride ? detectTranslateFollowup(queryToSend) : null;
    const prevBotMsg = targetTranslateLang
      ? [...messages].reverse().find(m => m.role === 'assistant' && !m.isError && !m.isAbstention && !m.degenerationFlagged && m.content)
      : null;

    setMessages(prev => [...prev, userMessage]);
    setInputQuery('');
    setIsLoading(true);

    if (targetTranslateLang && prevBotMsg) {
      try {
        const res = await fetch(`${API_BASE}/api/translate`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ text: prevBotMsg.content, target_lang: targetTranslateLang })
        });
        if (!res.ok) throw new Error(`HTTP error ${res.status}`);
        const data = await res.json();
        setMessages(prev => [
          ...prev,
          {
            id: Date.now() + 1,
            role: 'assistant',
            content: data.translated_text,
            citations: prevBotMsg.citations || [],
            proceduralGuide: prevBotMsg.proceduralGuide,
            domain: prevBotMsg.domain,
            relevanceScore: prevBotMsg.relevanceScore,
            isAbstention: false,
            degenerationFlagged: false,
            allowDraft: prevBotMsg.allowDraft,
            userQuery: prevBotMsg.userQuery,
            translatedFromId: prevBotMsg.id
          }
        ]);
      } catch (err) {
        console.error('Follow-up translation error:', err);
        setMessages(prev => [
          ...prev,
          {
            id: Date.now() + 1,
            role: 'assistant',
            content: targetTranslateLang === 'ne'
              ? 'अनुवाद गर्न सकिएन। कृपया फेरि प्रयास गर्नुहोस्।'
              : 'Could not translate the previous answer. Please try again.',
            isError: true
          }
        ]);
      } finally {
        setIsLoading(false);
      }
      return;
    }

    // Save session in sidebar
    setSessions(prev => {
      const exists = prev.find(s => s.id === currentSessionId);
      if (!exists) {
        return [{ id: currentSessionId, title: queryToSend.trim(), date: new Date().toLocaleDateString() }, ...prev];
      }
      return prev;
    });

    try {
      const response = await fetch(`${API_BASE}/api/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          query: queryToSend.trim(),
          domain: domainToSend,
          session_id: currentSessionId,
          provider: 'auto'
        })
      });

      if (!response.ok) throw new Error(`HTTP error ${response.status}`);

      const data = await response.json();

      const botMessage = {
        id: data.query_id || Date.now(),
        role: 'assistant',
        content: data.answer,
        citations: data.citations || [],
        proceduralGuide: data.procedural_guide,
        domain: data.domain,
        warningStatus: data.warning_status,
        warningMessage: data.warning_message,
        relevanceScore: data.relevance_score,
        isAbstention: Boolean(data.is_abstention),
        degenerationFlagged: Boolean(data.degeneration_flagged),
        allowDraft: data.allow_draft !== false && !data.is_abstention && !data.degeneration_flagged,
        requestedDomain: data.requested_domain || domainToSend,
        routerPredictedDomain: data.router_predicted_domain,
        domainMismatch: Boolean(data.domain_mismatch),
        suggestedDomain: data.suggested_domain,
        queryId: data.query_id,
        userQuery: queryToSend.trim()
      };

      setMessages(prev => [...prev, botMessage]);
    } catch (err) {
      console.error("Chat error:", err);
      setMessages(prev => [
        ...prev,
        {
          id: Date.now(),
          role: 'assistant',
          content: t.errorConnecting,
          isError: true
        }
      ]);
    } finally {
      setIsLoading(false);
    }
  };

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  return (
    <div className="chatbot-shell">
      {/* Collapsible Sidebar */}
      <aside className={`sidebar ${sidebarOpen ? '' : 'collapsed'}`}>
        <div className="sidebar-header">
          <div className="sidebar-brand">
            <div className="sidebar-brand-icon">
              <Scale size={20} />
            </div>
            <div className="sidebar-brand-text">
              <h2>NyayaSathi</h2>
              <p>Nepal Legal AI</p>
            </div>
          </div>
          <button 
            className="icon-btn" 
            onClick={() => setSidebarOpen(false)}
            style={{ color: '#94a3b8', borderColor: '#334155' }}
            title="Collapse Sidebar"
          >
            <PanelLeftClose size={18} />
          </button>
        </div>

        <button className="new-chat-btn" onClick={startNewChat}>
          <Plus size={18} />
          <span>{t.newChat}</span>
        </button>

        <div className="sidebar-history-label">{t.historyTitle}</div>

        <div className="sidebar-history-list">
          {sessions.length === 0 ? (
            <p style={{ padding: '10px 16px', fontSize: '0.8rem', color: '#64748b' }}>
              {t.noHistory}
            </p>
          ) : (
            sessions.map(s => (
              <div
                key={s.id}
                className={`history-item ${s.id === currentSessionId ? 'active' : ''}`}
                onClick={() => loadSessionHistory(s.id)}
              >
                <div className="history-item-main">
                  <MessageSquare size={14} style={{ flexShrink: 0, opacity: 0.7 }} />
                  <span className="history-item-title">{s.title}</span>
                </div>
                <button 
                  className="history-item-del" 
                  onClick={(e) => deleteSession(e, s.id)}
                  title="Delete chat"
                >
                  <Trash2 size={13} />
                </button>
              </div>
            ))
          )}
        </div>

        <div className="sidebar-footer">
          <div>TU IOE BCT Final Year Project</div>
          <div className="system-status-chip">
            <div className="status-dot"></div>
            <span>{systemStats.total_chunks} legal chunks indexed</span>
          </div>
        </div>
      </aside>

      {/* Main Chat Stage */}
      <div className="main-stage">
        {/* Top Navbar */}
        <header className="top-navbar">
          <div className="nav-left">
            {!sidebarOpen && (
              <button 
                className="icon-btn" 
                onClick={() => setSidebarOpen(true)}
                title="Open Sidebar"
              >
                <PanelLeftOpen size={18} />
              </button>
            )}
            <div className="nav-title">{t.appTitle}</div>
          </div>

          {/* Domain Selection Tabs */}
          <div className="domain-pill-group">
            {Object.entries(t.domains).map(([key, label]) => (
              <button
                key={key}
                className={`nav-domain-pill ${selectedDomain === key ? 'active' : ''}`}
                onClick={() => setSelectedDomain(key)}
              >
                {label}
              </button>
            ))}
          </div>

          <div className="nav-right">
            {messages.length > 0 && (
              <button 
                className="export-btn" 
                onClick={exportTranscript}
                title="Download chat consultation transcript"
              >
                <Download size={14} />
                <span>{t.exportChat}</span>
              </button>
            )}
            <button className="lang-switch-btn" onClick={toggleLanguage}>
              <Globe size={15} />
              <span>{t.langToggle}</span>
            </button>
          </div>
        </header>

        {/* Chat Messages Feed */}
        <div className="chat-feed">
          <div className="feed-container">
            {messages.length === 0 ? (
              <div className="welcome-hero">
                <div className="hero-emblem">
                  <Scale size={32} />
                </div>
                <h1>{t.welcomeTitle}</h1>
                <p>{t.welcomeSubtitle}</p>

                <div className="suggestions-grid">
                  {t.sampleQuestions.map((sample, idx) => (
                    <button
                      key={idx}
                      className="prompt-card"
                      onClick={() => {
                        setSelectedDomain(sample.domain || 'auto');
                        handleSend(sample.q);
                      }}
                    >
                      <span className="prompt-card-text">{sample.q}</span>
                      <ArrowRight size={16} color="#2563eb" style={{ flexShrink: 0 }} />
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              messages.map(msg => (
                <div 
                  key={msg.id} 
                  className={`message-turn ${msg.role === 'user' ? 'user-turn' : 'bot-turn'}`}
                >
                  {msg.role === 'assistant' && (
                    <div className="turn-avatar bot">
                      <Scale size={18} />
                    </div>
                  )}

                  <div className="turn-content">
                    {msg.role === 'user' ? (
                      <div className="user-bubble">{msg.content}</div>
                    ) : (
                      <div className={`assistant-card ${msg.isAbstention || msg.degenerationFlagged ? 'refusal-card' : ''}`}>
                        <div className="answer-body">
                          {msg.showingTranslated && msg.translatedContent ? msg.translatedContent : msg.content}
                        </div>

                        {/* Domain mismatch suggestion banner (never silently overrides user selection) */}
                        {msg.domainMismatch && msg.suggestedDomain && (
                          <div className="domain-switch-banner">
                            <div className="domain-switch-text">
                              <AlertTriangle size={15} style={{ flexShrink: 0 }} />
                              <span>
                                {t.domainMismatchBody}{' '}
                                <strong>{t.domainMismatchTitle} {t.domains[msg.suggestedDomain] || msg.suggestedDomain}</strong>
                              </span>
                            </div>
                            <button
                              type="button"
                              className="domain-switch-btn"
                              onClick={() => {
                                setSelectedDomain(msg.suggestedDomain);
                                handleSend(msg.userQuery, msg.suggestedDomain);
                              }}
                            >
                              {t.switchToDomain} ({t.domains[msg.suggestedDomain] || msg.suggestedDomain})
                            </button>
                          </div>
                        )}

                        {/* Guard Warning Banner (only non-abstention warnings) */}
                        {msg.warningStatus && msg.warningMessage && !msg.isAbstention && !msg.degenerationFlagged && (
                          <div className="guard-banner warning">
                            <AlertTriangle size={15} />
                            <span>{msg.warningMessage}</span>
                          </div>
                        )}

                        {/* Abstention quick Auto-retry action */}
                        {(msg.isAbstention || msg.degenerationFlagged) && msg.requestedDomain && msg.requestedDomain !== 'auto' && !msg.domainMismatch && (
                          <div style={{ marginTop: 10 }}>
                            <button
                              type="button"
                              className="domain-switch-btn"
                              onClick={() => {
                                setSelectedDomain('auto');
                                handleSend(msg.userQuery, 'auto');
                              }}
                            >
                              {t.tryAutoRetry}
                            </button>
                          </div>
                        )}

                        {/* Strict Grounded Citations Panel (HIDDEN on abstention / degeneration) */}
                        {!msg.isAbstention && !msg.degenerationFlagged && msg.citations && msg.citations.length > 0 && (
                          <div className="citations-panel">
                            <div className="citations-label">
                              <div className="citations-label-title">
                                <BookOpen size={14} />
                                <span>{t.citationsTitle}</span>
                              </div>
                              {msg.relevanceScore !== undefined && (
                                <span className="confidence-tag">
                                  <ShieldCheck size={12} style={{ display: 'inline', marginRight: 3 }} />
                                  {t.relevanceLabel} {Math.round(msg.relevanceScore * 100)}% ({t.guardPassed})
                                </span>
                              )}
                            </div>

                            <div className="citations-grid">
                              {msg.citations.map((c, i) => (
                                <div key={i} className="citation-chip">
                                  <span className="citation-act-name">{c.act_name}</span>
                                  <span className="citation-section-tag">
                                    {c.chapter && `${c.chapter} • `}{c.section_number}
                                  </span>
                                </div>
                              ))}
                            </div>
                          </div>
                        )}

                        {/* Phase 8: Actionable Procedural Guidance & Limitation Card (HIDDEN on abstention / degeneration) */}
                        {!msg.isAbstention && !msg.degenerationFlagged && msg.proceduralGuide && (
                          <div className="procedural-card">
                            <div className="procedural-header">
                              <div className="procedural-header-title">
                                <Compass size={15} />
                                <span>{t.proceduralTitle}</span>
                              </div>
                              {msg.proceduralGuide.limitation_period && (
                                <span className="limitation-badge">
                                  <Clock size={12} style={{ display: 'inline', marginRight: 4 }} />
                                  <strong>{t.limitationLabel}</strong> {msg.proceduralGuide.limitation_period}
                                </span>
                              )}
                            </div>

                            {msg.proceduralGuide.competent_authority && (
                              <div className="procedural-row">
                                <strong>{t.authorityLabel}</strong>
                                <span>{msg.proceduralGuide.competent_authority}</span>
                              </div>
                            )}

                            {msg.proceduralGuide.required_documents && msg.proceduralGuide.required_documents.length > 0 && (
                              <div className="procedural-section">
                                <div className="procedural-section-label">{t.docsLabel}</div>
                                <div className="doc-tags-wrap">
                                  {msg.proceduralGuide.required_documents.map((doc, idx) => (
                                    <span key={idx} className="doc-tag">✓ {doc}</span>
                                  ))}
                                </div>
                              </div>
                            )}

                            {msg.proceduralGuide.action_steps && msg.proceduralGuide.action_steps.length > 0 && (
                              <div className="procedural-section">
                                <div className="procedural-section-label">{t.stepsLabel}</div>
                                <ul className="action-steps-list">
                                  {msg.proceduralGuide.action_steps.map((st, idx) => (
                                    <li key={idx}>{st}</li>
                                  ))}
                                </ul>
                              </div>
                            )}
                          </div>
                        )}

                        {/* Official Nepal Emergency Helplines Strip (visible on all replies including refusals) */}
                        <div className="emergency-helpline-strip" role="note" aria-label="Emergency Helplines">
                          <span className="helpline-label">
                            {lang === 'ne' ? 'आपतकालीन नम्बर:' : 'Emergency Helplines:'}
                          </span>
                          <a href="tel:100" className="helpline-link">
                            {lang === 'ne' ? 'प्रहरी: 100' : 'Police: 100'}
                          </a>
                          <span className="helpline-dot">•</span>
                          <a href="tel:1145" className="helpline-link">
                            {lang === 'ne' ? 'महिला हेल्पलाइन: 1145' : 'Women Helpline: 1145'}
                          </a>
                          <span className="helpline-dot">•</span>
                          <a href="tel:1098" className="helpline-link">
                            {lang === 'ne' ? 'बाल हेल्पलाइन: 1098' : 'Child Helpline: 1098'}
                          </a>
                        </div>

                        {/* Response Action Toolbar */}
                        <div className="response-toolbar">
                          <span style={{ fontSize: '0.72rem' }}>
                            Domain: <strong>{msg.domain || 'General'}</strong>
                          </span>
                          <div className="toolbar-actions">
                            {/* Browser-Native Listen / Read Aloud Button */}
                            {!msg.isAbstention && !msg.degenerationFlagged && msg.content && (
                              <button
                                className={`tool-btn ${speakingId === msg.id ? 'active-speaking' : ''}`}
                                onClick={() => handleSpeakMessage(msg)}
                                title={speakingId === msg.id ? 'Stop reading' : 'Read answer aloud'}
                              >
                                {speakingId === msg.id ? <Square size={12} /> : <Volume2 size={13} />}
                                <span>
                                  {speakingId === msg.id
                                    ? (lang === 'ne' ? 'रोक्नुहोस्' : 'Stop')
                                    : (lang === 'ne' ? 'सुन्नुहोस्' : 'Listen')}
                                </span>
                              </button>
                            )}

                            {/* Phase 8: Petition Draft Button (HIDDEN on abstention / degeneration) */}
                            {!msg.isAbstention && !msg.degenerationFlagged && msg.allowDraft !== false && (
                              <button 
                                className="tool-btn draft-trigger-btn"
                                onClick={() => handleOpenDraftModal(msg)}
                                title="Generate standard legal petition or FIR draft"
                              >
                                <FileText size={13} />
                                <span>{t.generateDraft}</span>
                              </button>
                            )}

                            {/* 1-Click EN <-> NE Translation Toggle (HIDDEN on abstention / degeneration) */}
                            {!msg.isAbstention && !msg.degenerationFlagged && msg.content && (
                              <button
                                className="tool-btn"
                                onClick={() => handleTranslateMessage(msg)}
                                disabled={Boolean(translatingIds[msg.id])}
                                title="Translate this exact answer between English and Nepali"
                              >
                                <Globe size={13} />
                                <span>
                                  {translatingIds[msg.id]
                                    ? (detectTextLang(msg.content) === 'en' ? 'अनुवाद हुँदै...' : 'Translating...')
                                    : msg.showingTranslated
                                      ? (detectTextLang(msg.content) === 'en' ? 'Show English' : 'नेपाली हेर्नुहोस्')
                                      : (detectTextLang(msg.content) === 'en' ? 'नेपालीमा अनुवाद' : 'Translate to English')}
                                </span>
                              </button>
                            )}

                            <button 
                              className="tool-btn"
                              onClick={() => handleCopy(msg.showingTranslated && msg.translatedContent ? msg.translatedContent : msg.content, msg.id)}
                            >
                              {copiedId === msg.id ? (
                                <>
                                  <Check size={13} color="#059669" />
                                  <span style={{ color: '#059669' }}>{t.copied}</span>
                                </>
                              ) : (
                                <>
                                  <Copy size={13} />
                                  <span>{t.copy}</span>
                                </>
                              )}
                            </button>

                            {/* Feedback Thumb Buttons */}
                            {msg.queryId && (
                              <>
                                <button
                                  className={`tool-btn ${feedbackGiven[msg.queryId] === 1 ? 'active-positive' : ''}`}
                                  onClick={() => openFeedbackPrompt(msg.queryId, 1)}
                                  title="Accurate legal citation"
                                >
                                  <ThumbsUp size={13} />
                                </button>
                                <button
                                  className={`tool-btn ${feedbackGiven[msg.queryId] === -1 ? 'active-negative' : ''}`}
                                  onClick={() => openFeedbackPrompt(msg.queryId, -1)}
                                  title="Inaccurate or incomplete"
                                >
                                  <ThumbsDown size={13} />
                                </button>
                              </>
                            )}
                          </div>
                        </div>

                        {/* Interactive Feedback Comment Box */}
                        {activeFeedbackQueryId === msg.queryId && (
                          <div className="feedback-box">
                            <input
                              type="text"
                              className="feedback-input"
                              placeholder={t.feedbackPlaceholder}
                              value={feedbackComment}
                              onChange={(e) => setFeedbackComment(e.target.value)}
                              autoFocus
                            />
                            <div className="feedback-actions">
                              <button 
                                className="feedback-cancel-btn"
                                onClick={() => setActiveFeedbackQueryId(null)}
                              >
                                {t.cancelFeedback}
                              </button>
                              <button 
                                className="feedback-submit-btn"
                                onClick={submitFeedback}
                              >
                                {t.submitFeedback}
                              </button>
                            </div>
                          </div>
                        )}
                      </div>
                    )}
                  </div>

                  {msg.role === 'user' && (
                    <div className="turn-avatar user">
                      You
                    </div>
                  )}
                </div>
              ))
            )}

            {/* Pulsing Loading Animation */}
            {isLoading && (
              <div className="message-turn bot-turn">
                <div className="turn-avatar bot">
                  <Scale size={18} />
                </div>
                <div className="turn-content">
                  <div className="assistant-card">
                    <div className="typing-skeleton">
                      <div className="pulse-dot"></div>
                      <div className="pulse-dot"></div>
                      <div className="pulse-dot"></div>
                      <span style={{ marginLeft: 6 }}>{t.searchingStatus}</span>
                    </div>
                  </div>
                </div>
              </div>
            )}

            <div ref={chatBottomRef} />
          </div>
        </div>

        {/* Input Bar Dock */}
        <footer className="input-dock">
          <div className="input-box-wrapper">
            <textarea
              ref={textareaRef}
              className="input-textarea"
              placeholder={t.inputPlaceholder}
              value={inputQuery}
              onChange={(e) => setInputQuery(e.target.value)}
              onKeyDown={handleKeyDown}
              disabled={isLoading}
              rows={1}
            />
            <div className="input-controls">
              <div className="input-domain-indicator">
                <Scale size={13} />
                <span>Active: {t.domains[selectedDomain]}</span>
              </div>
              <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                <button 
                  type="button"
                  className={`mic-btn ${isListening ? 'listening' : ''}`}
                  onClick={toggleSpeechRecognition}
                  title={isListening ? t.listening : t.voiceInput}
                >
                  {isListening ? <MicOff size={16} /> : <Mic size={16} />}
                </button>
                <button 
                  className="input-send-btn"
                  onClick={() => handleSend()}
                  disabled={!inputQuery.trim() || isLoading}
                  title="Send Question"
                >
                  <Send size={16} />
                </button>
              </div>
            </div>
          </div>
          <p className="dock-disclaimer">{t.disclaimer}</p>
        </footer>
      </div>

      {/* Phase 8: Legal Petition / Draft Modal */}
      {draftModalOpen && (
        <div className="modal-overlay" onClick={() => setDraftModalOpen(false)}>
          <div className="modal-container" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <div className="modal-title-wrap">
                <FileText size={20} className="modal-icon" />
                <h3>{activeDraft?.draft_title || t.draftModalTitle}</h3>
              </div>
              <button 
                className="icon-btn" 
                onClick={() => setDraftModalOpen(false)}
                style={{ border: 'none', background: 'transparent' }}
              >
                <X size={18} />
              </button>
            </div>

            <div className="modal-body">
              {isGeneratingDraft ? (
                <div className="modal-loading">
                  <div className="pulse-dot"></div>
                  <div className="pulse-dot"></div>
                  <div className="pulse-dot"></div>
                  <span style={{ marginLeft: 6 }}>कानुनी ढाँचा तयार गर्दै... (Preparing statutory draft...)</span>
                </div>
              ) : activeDraft ? (
                <>
                  <div className="modal-meta-box">
                    <div><strong>{t.authorityLabel}</strong> {activeDraft.target_authority}</div>
                    <div><strong>कानुनी आधार:</strong> {activeDraft.statutory_grounds.join(', ')}</div>
                  </div>
                  <div className="draft-preview-box">
                    <pre>{activeDraft.draft_text}</pre>
                  </div>
                </>
              ) : (
                <p style={{ padding: 16, color: '#dc2626' }}>ढाँचा तयार हुन सकेन। कृपया पुनः प्रयास गर्नुहोस्।</p>
              )}
            </div>

            <div className="modal-footer">
              <button className="btn-secondary" onClick={() => setDraftModalOpen(false)}>
                {t.closeModal}
              </button>
              <button 
                className="btn-secondary" 
                onClick={handlePrintDraft} 
                disabled={!activeDraft || isGeneratingDraft}
              >
                <Printer size={14} />
                <span>{t.printDraft}</span>
              </button>
              <button 
                className="btn-primary" 
                onClick={handleCopyDraft} 
                disabled={!activeDraft || isGeneratingDraft}
              >
                {draftCopied ? <Check size={14} color="#059669" /> : <Copy size={14} />}
                <span>{draftCopied ? t.copied : t.copyDraft}</span>
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
