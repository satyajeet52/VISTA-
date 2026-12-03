import React, { useState, useEffect, useRef } from 'react';
import {
  ArrowLeft,
  Send,
  Trash2,
  Copy,
  Check,
  Bot,
  User,
  Mic,
  MicOff,
  Info,
  ShieldCheck,
} from 'lucide-react';
import type { ChatTurn } from '../types';

interface ChatAssistantWorkspaceProps {
  onBackToHub: () => void;
}

const STARTER_PROMPTS = [
  'What are the core capabilities of VISTA?',
  'Explain quantum computing in simple everyday analogies.',
  'Tell me a fascinating story about an ancient mystery.',
  'What is the best framework for making difficult life decisions?',
];

export const ChatAssistantWorkspace: React.FC<ChatAssistantWorkspaceProps> = ({
  onBackToHub,
}) => {
  const [messages, setMessages] = useState<ChatTurn[]>([
    {
      id: 'welcome',
      role: 'assistant',
      content:
        '👋 Welcome to **VISTA Chat Assistant**!\n\nI am your conversational AI companion. Feel free to explore ideas, ask questions, or engage in thoughtful discussions. You can type your message or tap the **Microphone** to speak naturally!\n\n*(Note: Equipped with safety guardrails against scams, adult content, and abuse. For coding tasks, please use the dedicated Code Assistant module).*',
      engine: 'Groq LPU (Ultra-Fast)',
      timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
    },
  ]);
  const [input, setInput] = useState('');
  const [temperature] = useState(0.7);
  const [isLoading, setIsLoading] = useState(false);
  const [copiedId, setCopiedId] = useState<string | null>(null);

  // Voice Input (Web Speech API)
  const [isListening, setIsListening] = useState(false);
  const [speechNotice, setSpeechNotice] = useState<string | null>(null);
  const recognitionRef = useRef<any>(null);

  const messagesEndRef = useRef<HTMLDivElement>(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages, isLoading]);

  // Voice recognition toggle
  const toggleVoiceInput = () => {
    setSpeechNotice(null);
    const SpeechRecognition =
      (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition;

    if (!SpeechRecognition) {
      setSpeechNotice('Voice recognition is supported in Google Chrome, Microsoft Edge, and Chromium browsers.');
      setTimeout(() => setSpeechNotice(null), 5000);
      return;
    }

    if (isListening) {
      try {
        recognitionRef.current?.stop();
      } catch {}
      setIsListening(false);
      return;
    }

    try {
      const recognition = new SpeechRecognition();
      recognitionRef.current = recognition;
      recognition.continuous = false;
      recognition.interimResults = true;
      recognition.lang = navigator.language || 'en-IN';

      recognition.onstart = () => {
        setIsListening(true);
      };

      recognition.onresult = (event: any) => {
        let transcript = '';
        for (let i = event.resultIndex; i < event.results.length; i++) {
          transcript += event.results[i][0].transcript;
        }
        if (transcript) {
          setInput((prev) => {
            const trimmed = prev.trim();
            return trimmed ? `${trimmed} ${transcript}` : transcript;
          });
        }
      };

      recognition.onerror = (event: any) => {
        console.error('Speech recognition error:', event.error);
        setIsListening(false);
        if (event.error === 'not-allowed') {
          setSpeechNotice('Microphone permission denied. Please allow microphone access in browser settings.');
          setTimeout(() => setSpeechNotice(null), 5000);
        }
      };

      recognition.onend = () => {
        setIsListening(false);
      };

      recognition.start();
    } catch (err: any) {
      console.error('Failed to start speech recognition:', err);
      setIsListening(false);
    }
  };

  const handleSend = async (overridePrompt?: string) => {
    const userText = (overridePrompt || input).trim();
    if (!userText || isLoading) return;

    if (isListening) {
      try {
        recognitionRef.current?.stop();
      } catch {}
      setIsListening(false);
    }

    const userMsg: ChatTurn = {
      id: `user_${Date.now()}`,
      role: 'user',
      content: userText,
      timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
    };

    const botMsgId = `bot_${Date.now() + 1}`;
    const botMsg: ChatTurn = {
      id: botMsgId,
      role: 'assistant',
      content: '',
      engine: 'Groq LPU (Ultra-Fast)',
      timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
      isStreaming: true,
    };

    const newHistory = [...messages, userMsg];
    setMessages([...newHistory, botMsg]);
    setInput('');
    setIsLoading(true);

    try {
      const payloadMessages = newHistory.map((m) => ({
        role: m.role,
        content: m.content,
      }));

      const res = await fetch('/api/chat/stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          messages: payloadMessages,
          persona: 'general',
          temperature: temperature,
        }),
      });

      if (!res.ok || !res.body) {
        throw new Error('Chat service encountered an error.');
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder('utf-8');
      let buffer = '';

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        const lines = buffer.split('\n');
        buffer = lines.pop() || '';

        for (const line of lines) {
          const trimmed = line.trim();
          if (!trimmed.startsWith('data:')) continue;
          const jsonStr = trimmed.slice(5).trim();
          if (!jsonStr) continue;

          try {
            const data = JSON.parse(jsonStr);
            if (data.type === 'start' || data.type === 'switch') {
              setMessages((prev) =>
                prev.map((m) => (m.id === botMsgId ? { ...m, engine: data.engine } : m))
              );
            } else if (data.type === 'chunk' && data.text) {
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === botMsgId ? { ...m, content: m.content + data.text } : m
                )
              );
            } else if (data.type === 'error') {
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === botMsgId
                    ? { ...m, content: (m.content ? m.content + '\n\n' : '') + `⚠️ ${data.text}` }
                    : m
                )
              );
            }
          } catch {
            // ignore non-json lines
          }
        }
      }
    } catch (err: any) {
      setMessages((prev) =>
        prev.map((m) =>
          m.id === botMsgId
            ? {
                ...m,
                content:
                  m.content ||
                  `⚠️ Error: ${err.message || 'Could not communicate with chat engine.'}`,
                engine: 'System Error',
              }
            : m
        )
      );
    } finally {
      setMessages((prev) =>
        prev.map((m) => (m.id === botMsgId ? { ...m, isStreaming: false } : m))
      );
      setIsLoading(false);
    }
  };

  const handleCopy = (id: string, text: string) => {
    navigator.clipboard.writeText(text);
    setCopiedId(id);
    setTimeout(() => setCopiedId(null), 2000);
  };

  const handleClearChat = () => {
    setMessages([
      {
        id: 'welcome_reset',
        role: 'assistant',
        content: 'Conversation reset. How can I assist you next? Type a message or speak using the mic!',
        engine: 'Groq LPU (Ultra-Fast)',
        timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
      },
    ]);
  };

  return (
    <div className="flex flex-col h-full max-w-5xl mx-auto p-4 lg:p-6 space-y-4">
      {/* Top Header & Navigation */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/[0.08] pb-3 shrink-0">
        <div className="flex items-center gap-3">
          <button
            onClick={onBackToHub}
            className="flex items-center gap-2 rounded-lg border border-white/[0.08] bg-[#12121a] px-3 py-1.5 text-xs font-medium text-zinc-300 hover:border-white/20 hover:text-white transition-colors"
          >
            <ArrowLeft className="h-3.5 w-3.5" />
            VISTA Hub
          </button>
          <div className="h-4 w-[1px] bg-white/[0.1]" />
          <div className="inline-flex items-center gap-2 rounded-full border border-violet-500/30 bg-violet-500/10 px-3 py-0.5 text-xs text-violet-300">
            <span className="flex h-1.5 w-1.5 rounded-full bg-violet-400 animate-pulse" />
            Module 03 · Conversational Intelligence Copilot
          </div>
        </div>

        <div className="flex items-center gap-3">
          <div className="hidden sm:inline-flex items-center gap-1.5 rounded-lg border border-white/[0.08] bg-[#14141f] px-3 py-1 text-xs font-mono text-zinc-300">
            <span className="h-2 w-2 rounded-full bg-emerald-400" />
            <span>Groq LPU · Ultra-Fast Inference</span>
          </div>

          <button
            onClick={handleClearChat}
            className="flex items-center gap-1.5 rounded-lg border border-white/[0.08] bg-[#14141f] px-3 py-1.5 text-xs font-medium text-zinc-400 hover:text-rose-300 hover:border-rose-500/30 transition-colors"
            title="Reset conversation"
          >
            <Trash2 className="h-3.5 w-3.5" />
            <span>Reset</span>
          </button>
        </div>
      </div>

      {/* Scope & Safety Banner */}
      <div className="flex items-center justify-between gap-2 rounded-xl border border-emerald-500/20 bg-gradient-to-r from-emerald-950/20 via-zinc-900 to-indigo-950/20 px-3.5 py-2.5 text-xs text-zinc-300 shrink-0">
        <div className="flex items-center gap-2">
          <ShieldCheck className="h-4 w-4 text-emerald-400 shrink-0" />
          <span>
            <strong>Safe Conversational Mode:</strong> Strict guardrails active against scams, adult content, and abusive language. Code generation requests are redirected to Code Assistant.
          </span>
        </div>
      </div>

      {/* Messages Scroll Area */}
      <div className="flex-1 overflow-y-auto space-y-4 rounded-xl border border-white/[0.06] bg-[#0c0c12] p-4 lg:p-6 shadow-inner min-h-[380px]">
        {messages.map((m) => {
          const isUser = m.role === 'user';
          return (
            <div
              key={m.id}
              className={`flex gap-3 max-w-4xl ${isUser ? 'ml-auto flex-row-reverse' : 'mr-auto'}`}
            >
              {/* Avatar */}
              <div
                className={`flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border ${
                  isUser
                    ? 'border-indigo-500/40 bg-indigo-600 text-white'
                    : 'border-violet-500/40 bg-[#1a1728] text-violet-300'
                }`}
              >
                {isUser ? <User className="h-4 w-4" /> : <Bot className="h-4 w-4" />}
              </div>

              {/* Message Content Bubble */}
              <div
                className={`relative group rounded-2xl p-4 text-sm leading-relaxed ${
                  isUser
                    ? 'bg-gradient-to-tr from-indigo-600 to-indigo-700 text-white shadow-md'
                    : 'border border-white/[0.08] bg-[#14141e] text-zinc-200 shadow-md'
                }`}
              >
                {!isUser && m.engine && (
                  <div className="flex items-center justify-between gap-4 mb-2 border-b border-white/[0.06] pb-1.5 text-[10px] font-mono text-zinc-500">
                    <span className="text-violet-400 font-semibold">{m.engine}</span>
                    <span>{m.timestamp}</span>
                  </div>
                )}

                {!isUser && m.isStreaming && !m.content ? (
                  <div className="flex items-center gap-2 text-zinc-400 py-1">
                    <div className="h-3.5 w-3.5 border-2 border-violet-400 border-t-transparent rounded-full animate-spin" />
                    <span className="text-xs font-mono">Formulating response...</span>
                  </div>
                ) : (
                  <div className="prose prose-invert max-w-none text-sm whitespace-pre-wrap font-sans">
                    {m.content}
                  </div>
                )}

                {/* Copy Button */}
                {!isUser && m.content && (
                  <button
                    onClick={() => handleCopy(m.id, m.content)}
                    className="absolute right-3 top-3 p-1 rounded border border-white/[0.08] bg-[#1c1c28] opacity-0 group-hover:opacity-100 transition-opacity text-zinc-400 hover:text-white"
                    title="Copy message"
                  >
                    {copiedId === m.id ? (
                      <Check className="h-3 w-3 text-emerald-400" />
                    ) : (
                      <Copy className="h-3 w-3" />
                    )}
                  </button>
                )}
              </div>
            </div>
          );
        })}

        <div ref={messagesEndRef} />
      </div>

      {/* Starter Chips (Only shown if 1 message) */}
      {messages.length <= 1 && (
        <div className="flex flex-wrap gap-2 text-xs pt-1 shrink-0">
          <span className="text-zinc-500 font-mono text-[11px] uppercase tracking-wider py-1">
            Quick Starters:
          </span>
          {STARTER_PROMPTS.map((prompt, idx) => (
            <button
              key={idx}
              onClick={() => handleSend(prompt)}
              className="rounded-lg border border-white/[0.06] bg-[#14141d] px-3 py-1 text-zinc-300 hover:border-violet-500/30 hover:text-violet-300 transition-colors"
            >
              {prompt}
            </button>
          ))}
        </div>
      )}

      {/* Live Voice Indicator Toast */}
      {isListening && (
        <div className="flex items-center justify-between rounded-xl border border-rose-500/40 bg-gradient-to-r from-rose-950/40 to-red-900/30 px-4 py-2 text-xs text-rose-200 animate-pulse shrink-0 shadow-lg">
          <div className="flex items-center gap-2">
            <span className="flex h-2.5 w-2.5 rounded-full bg-rose-500 animate-ping" />
            <span className="font-semibold">🎙️ Listening... Speak naturally in Hindi, Hinglish, or English!</span>
          </div>
          <button
            onClick={toggleVoiceInput}
            className="text-xs text-rose-300 underline hover:text-white"
          >
            Stop Recording
          </button>
        </div>
      )}

      {/* Speech Notice Alert */}
      {speechNotice && (
        <div className="flex items-center gap-2 rounded-xl border border-amber-500/30 bg-amber-500/10 px-3 py-1.5 text-xs text-amber-300 shrink-0">
          <Info className="h-4 w-4 shrink-0" />
          <span>{speechNotice}</span>
        </div>
      )}

      {/* Input Bar with Voice & Send */}
      <div className="relative flex items-center gap-2 rounded-xl border border-white/[0.1] bg-[#12121a] p-2 shadow-lg shrink-0">
        {/* Voice Input Button */}
        <button
          type="button"
          onClick={toggleVoiceInput}
          className={`flex h-9 w-9 shrink-0 items-center justify-center rounded-lg transition-all ${
            isListening
              ? 'bg-rose-600 text-white shadow-lg shadow-rose-600/40 animate-pulse ring-2 ring-rose-400'
              : 'border border-white/[0.08] bg-[#181824] text-zinc-400 hover:text-white hover:border-violet-500/40 hover:bg-[#1e1e2d]'
          }`}
          title={isListening ? 'Stop voice recording' : 'Speak using microphone (Voice Input)'}
        >
          {isListening ? <MicOff className="h-4 w-4" /> : <Mic className="h-4 w-4" />}
        </button>

        <textarea
          rows={1}
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
              e.preventDefault();
              handleSend();
            }
          }}
          placeholder="Chat with VISTA... (Type or click mic to speak)"
          disabled={isLoading}
          className="flex-1 resize-none bg-transparent px-2 py-1.5 text-sm text-white placeholder-zinc-500 focus:outline-none font-sans"
        />

        <button
          onClick={() => handleSend()}
          disabled={isLoading || !input.trim()}
          className="flex h-9 w-9 items-center justify-center rounded-lg bg-gradient-to-tr from-violet-600 to-indigo-500 text-white hover:brightness-110 active:scale-95 transition-all disabled:opacity-40 disabled:cursor-not-allowed shadow-md shadow-violet-500/20"
          title="Send message"
        >
          <Send className="h-4 w-4" />
        </button>
      </div>
    </div>
  );
};
