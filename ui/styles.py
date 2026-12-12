CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Cairo:wght@400;600;700&display=swap');

:root {
    --bg-main: #090e1a;
    --bg-surface: #10182b;
    --bg-elevated: #16213a;
    --border-subtle: rgba(148, 163, 184, 0.16);
    --border-accent: rgba(129, 140, 248, 0.45);
    --text-primary: #f8fafc;
    --text-muted: #94a3b8;
    --accent-start: #6366f1;
    --accent-end: #8b5cf6;
}

body, .gradio-container {
    background: radial-gradient(circle at top center, #131d38 0%, var(--bg-main) 55%) !important;
    color: var(--text-primary) !important;
    font-family: 'Inter', 'Cairo', system-ui, -apple-system, sans-serif !important;
}

.gradio-container {
    max-width: 1080px !important;
    margin: 0 auto !important;
    padding: 18px 20px 24px 20px !important;
}

/* Compact Glassmorphic Header Bar */
.top-bar {
    background: linear-gradient(135deg, rgba(30, 41, 59, 0.85), rgba(49, 46, 129, 0.62)) !important;
    border: 1px solid rgba(129, 140, 248, 0.28) !important;
    border-radius: 18px !important;
    padding: 14px 20px !important;
    margin-bottom: 12px !important;
    align-items: center !important;
    box-shadow: 0 10px 30px rgba(2, 6, 23, 0.35) !important;
}

.brand-title {
    margin: 0 !important;
    padding: 0 !important;
    background: transparent !important;
    border: none !important;
}

.brand-title h1 {
    color: #ffffff !important;
    font-size: 24px !important;
    font-weight: 800 !important;
    letter-spacing: -0.02em !important;
    margin: 0 0 2px 0 !important;
}

.brand-title p {
    color: #cbd5e1 !important;
    font-size: 13px !important;
    margin: 0 !important;
}

/* Compact New Chat Button inside Header */
.new-chat-btn {
    background: rgba(15, 23, 42, 0.72) !important;
    color: #e2e8f0 !important;
    border: 1px solid rgba(148, 163, 184, 0.28) !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    font-size: 13px !important;
    min-height: 40px !important;
    padding: 0 16px !important;
    transition: all 0.18s ease !important;
}

.new-chat-btn:hover {
    background: rgba(51, 65, 85, 0.9) !important;
    border-color: var(--border-accent) !important;
    color: #ffffff !important;
    transform: translateY(-1px) !important;
}

/* Clickable Quick-Action Starter Chips */
.quick-actions {
    gap: 10px !important;
    margin-bottom: 12px !important;
}

.starter-btn {
    background: rgba(16, 24, 43, 0.88) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 14px !important;
    color: #e2e8f0 !important;
    font-size: 13.5px !important;
    font-weight: 600 !important;
    min-height: 46px !important;
    padding: 10px 14px !important;
    transition: all 0.2s ease !important;
    box-shadow: 0 4px 14px rgba(2, 6, 23, 0.22) !important;
}

.starter-btn:hover {
    background: rgba(30, 41, 74, 0.95) !important;
    border-color: var(--border-accent) !important;
    color: #ffffff !important;
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 20px rgba(99, 102, 241, 0.18) !important;
}

/* Modern Chat Panel */
.chat-panel {
    border: 1px solid var(--border-subtle) !important;
    border-radius: 20px !important;
    background: rgba(13, 20, 36, 0.92) !important;
    box-shadow: 0 14px 36px rgba(2, 6, 23, 0.42) !important;
    overflow: hidden !important;
    margin-bottom: 12px !important;
}

/* Automatic RTL / LTR readability for Arabic, English, and Turkish messages */
.chat-panel .message,
.chat-panel .message p,
.chat-panel .message li,
.chat-panel .message h1,
.chat-panel .message h2,
.chat-panel .message h3,
.chat-panel .prose,
.chat-panel .prose * {
    unicode-bidi: normal !important;
    text-align: start !important;
    line-height: 1.75 !important;
    font-family: 'Inter', 'Cairo', system-ui, sans-serif !important;
}

.chat-panel .message.user {
    background: linear-gradient(135deg, #4f46e5, #6366f1) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 16px 16px 4px 16px !important;
}

.chat-panel .message.bot {
    background: rgba(23, 33, 56, 0.92) !important;
    color: #f1f5f9 !important;
    border: 1px solid rgba(148, 163, 184, 0.14) !important;
    border-radius: 16px 16px 16px 4px !important;
}

/* Unified Sleek Composer Bar */
.composer-row {
    background: var(--bg-surface) !important;
    border: 1px solid rgba(148, 163, 184, 0.22) !important;
    border-radius: 16px !important;
    padding: 8px 10px !important;
    gap: 10px !important;
    align-items: center !important;
    box-shadow: 0 8px 24px rgba(2, 6, 23, 0.35) !important;
}

.composer-row:focus-within {
    border-color: var(--border-accent) !important;
    box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.16) !important;
}

.composer textarea {
    background: transparent !important;
    color: #ffffff !important;
    border: none !important;
    box-shadow: none !important;
    font-size: 14.5px !important;
    line-height: 1.5 !important;
    padding: 8px 10px !important;
    unicode-bidi: plaintext !important;
    text-align: start !important;
}

.composer textarea::placeholder {
    color: #64748b !important;
}

.primary-btn {
    background: linear-gradient(135deg, var(--accent-start), var(--accent-end)) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 700 !important;
    font-size: 14px !important;
    min-height: 44px !important;
    padding: 0 20px !important;
    transition: all 0.18s ease !important;
    box-shadow: 0 4px 14px rgba(99, 102, 241, 0.35) !important;
}

.primary-btn:hover {
    filter: brightness(1.08) !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 18px rgba(99, 102, 241, 0.48) !important;
}

.primary-btn:disabled {
    opacity: 0.55 !important;
    transform: none !important;
}

footer {
    display: none !important;
}
"""

CUSTOM_JS = """
() => {
    const arabicRegex = /[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]/;

    function updateInputDir(el) {
        if (!el) return;
        const val = (el.value || "").trim();
        if (!val) {
            el.setAttribute("dir", "auto");
            el.style.direction = "ltr";
            el.style.textAlign = "left";
            return;
        }
        const isArabic = arabicRegex.test(val[0]) || (arabicRegex.test(val) && !/^[A-Za-z0-9]/.test(val));
        el.setAttribute("dir", isArabic ? "rtl" : "ltr");
        el.style.direction = isArabic ? "rtl" : "ltr";
        el.style.textAlign = isArabic ? "right" : "left";
    }

    function applyAutoDirection() {
        document.querySelectorAll(".composer textarea, .composer input").forEach((el) => {
            if (!el.dataset.rtlBound) {
                el.dataset.rtlBound = "1";
                el.setAttribute("dir", "auto");
                el.addEventListener("input", () => updateInputDir(el));
                el.addEventListener("keyup", () => updateInputDir(el));
                el.addEventListener("change", () => updateInputDir(el));
            }
            updateInputDir(el);
        });

        document.querySelectorAll(".chat-panel .message, .chat-panel .prose").forEach((el) => {
            const text = el.textContent || "";
            const isArabicBlock = arabicRegex.test(text);
            const targetDir = isArabicBlock ? "rtl" : "ltr";
            if (el.getAttribute("dir") !== targetDir) {
                el.setAttribute("dir", targetDir);
            }
            el.querySelectorAll("p, li, h1, h2, h3, ol, ul").forEach((child) => {
                if (child.getAttribute("dir") !== targetDir) {
                    child.setAttribute("dir", targetDir);
                }
            });
        });
    }

    applyAutoDirection();
    const observer = new MutationObserver(() => applyAutoDirection());
    observer.observe(document.body, { childList: true, subtree: true });
}
"""
