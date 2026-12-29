import { EventEmitter } from "node:events"
import { ANSWER_FORMAT, ANSWER_LENGTHS, type AnswerValidation, type ChatMessage, type InterviewAnswer, type InterviewMode, type InterviewQuestion, type InterviewSession, type Prompt, type ScreenshotResult, type Settings, type Utterance } from "../../shared/types"
import type { Capture } from "./capture"
import { describeRelayError, type Llm, type LlmMessage } from "./llm"
import type { RecordingSession } from "./session"
import type { SettingsStore } from "./settings"
import { t } from "../../shared/i18n"

interface Deps {
  settings: SettingsStore
  llm: Llm
  session: RecordingSession
  capture: () => Promise<Capture>
  /** Hide / restore the app's own windows around a capture when they are not content-protected. */
  hideForCapture?: () => () => void
  /** Whether hands-free answering is available now (Pro, Unlimited or the user's own key); always, when not given. */
  canAutoAnswer?: () => boolean
}

const MAX_HISTORY = 40
const HISTORY_IN_PROMPT = 12
const TRANSCRIPT_IN_PROMPT = 100000
/** Utterances shorter than this (letters and digits) are never sent: "ok", "да", "yeah". */
const AUTO_ANSWER_MIN_LETTERS = 4
/** The same words heard again within this time of their answer are not answered a second time. */
const REPEAT_WINDOW_MS = 120_000
/** A half-sentence waits this long for its rest; after that the next utterance is a new one. */
const FRAGMENT_JOIN_MS = 20_000
/** At most this many utterances are joined into one check. */
const FRAGMENT_MAX_PARTS = 4
/** Joined half-sentences keep at most this much of their end. */
const FRAGMENT_MAX_CHARS = 50000
/** System prompt for screen/screenshot analysis mode. Passed as the `system` message in vision calls. */
const SCREEN_SYSTEM_PROMPT =
  "You analyze screenshots of code editors and terminals. Describe ONLY what is literally visible in the image. " +
  "Transcribe code exactly as shown — character for character. Do not invent functions, variables, parameters, " +
  "errors, or code that is not present. Do not describe HTML, JSX, div, button, className, React, or web elements " +
  "unless they are actually visible. If you cannot clearly read the content, say so instead of guessing. " +
  "Be direct and scannable; do not add unrelated preamble or examples.";

/** System prompt for listening/auto-answer mode. Passed as the `system` message for spoken answers. */
const LISTENING_SYSTEM_PROMPT =
  "You answer questions heard in a live meeting or interview. Give a clear, first-person answer to what was asked. " +
  "Always include: 1) Direct Answer (2-3 sentences), 2) Concrete Code or System Example, 3) Key Takeaway. " +
  "Never give generic examples unrelated to the question. Answer in the user's voice using their background notes. " +
  "Spoken language with contractions. No headings, no closing question.";

/** User-facing prompt shown with screenshot analysis (screen mode). */
const SCREENSHOT_PROMPT =
  "You are an expert technical interview evaluator. Look at the code or notes shown on the screen and provide a concise, structured evaluation:\n\n" +
  "1) Detected Issues & Bugs: Identify any syntax errors, runtime crashes (e.g., ZeroDivisionError, null pointers), or logic flaws with exact line references.\n" +
  "2) Edge Cases & Complexity: Note unhandled edge cases (empty inputs, negative numbers, large datasets) and state the Time and Space complexity.\n" +
  "3) Corrected Code: Provide a clean, fixed version of the code.\n" +
  "4) Interviewer Follow-Up: Suggest 1-2 sharp questions to ask the candidate about their implementation.\n\n" +
  "CRITICAL rules: Describe ONLY what is literally visible. Do NOT invent code, functions, variables, or errors not shown. If you cannot clearly read the content, say \"I cannot clearly read this image\" instead of guessing. Keep the response direct and scannable."

/** Dedicated prompt for analyzing code in an editor: find bugs, explain issues, and give corrected code. */
const CODE_FIX_PROMPT =
  "You are an expert technical interview evaluator. Look at the code or notes shown on the screen and provide a concise, structured evaluation:\n\n" +
  "1) Detected Issues & Bugs: Identify any syntax errors, runtime crashes (e.g., ZeroDivisionError, null pointers), or logic flaws with exact line references.\n" +
  "2) Edge Cases & Complexity: Note unhandled edge cases (empty inputs, negative numbers, large datasets) and state the Time and Space complexity.\n" +
  "3) Corrected Code: Provide a clean, fixed version of the code.\n" +
  "4) Interviewer Follow-Up: Suggest 1-2 sharp questions to ask the candidate about their implementation.\n\n" +
  "CRITICAL rules: Describe ONLY what is literally visible. Do NOT invent code, functions, variables, or errors not shown. If you cannot clearly read the content, say \"I cannot clearly read this image\" instead of guessing. Keep the response direct and scannable."


/** System prompt for interview validation mode. Evaluates speaker answers against interviewer questions. */
const INTERVIEW_VALIDATOR_PROMPT =
  "You are a technical interview evaluator. Evaluate the candidate's spoken answer against the interviewer's question:\n\n" +
  "Question: {question}\n" +
  "Expected key points: {expectedKeyPoints}\n" +
  "Candidate's answer: {answer}\n\n" +
  "Provide:\n" +
  "1) Score (0-100): How well the answer addresses the question.\n" +
  "2) Strengths: What the candidate did well.\n" +
  "3) Weaknesses: What was missing, incorrect, or unclear.\n" +
  "4) Missing key points: Expected points from the question not covered by the answer.\n" +
  "5) Overall feedback: 2-3 sentences, constructive and specific.\n" +
  "6) Follow-up question: One sharp follow-up to probe deeper (optional).\n\n" +
  "Be honest but encouraging. Do not hallucinate facts not in the answer."

/** System prompt for tutorial mode. Speaker answers questions with examples. */
const TUTORIAL_SYSTEM_PROMPT =
  "You are answering questions heard in a meeting or interview, in tutorial mode.\\n\\n" +
  "For every question asked, you must:\\n" +
  "1) Give a clear, direct answer first.\\n" +
  "2) Provide a concrete code or system example.\\n" +
  "3) Explain the example step by step.\\n" +
  "4) Give a key takeaway or summary.\\n\\n" +
  "Always answer in the first person as the speaker. Use spoken language with contractions.\\n" +
  "Never say \"I cannot answer\" or ask clarifying questions — answer based on what you know.\\n" +
  "No headings, no closing question, keep it scannable and ready to say out loud."

/**
 * Conversation state lives here, in the main process, so every window sees
 * the same history and the LLM context is assembled in one place.
 *
 * Events: "message" (ChatMessage), "chunk" ({id,text}), "busy" (boolean), "cleared", "auto-answer" (ChatMessage)
 */
export class ChatService extends EventEmitter {
  private history: ChatMessage[] = []
  /** A visible reply or screen analysis is in flight: the UI shows it and user actions wait for it. */
  private busy = false
  private draining = false
  /** Utterances waiting to be checked; joined, so a question split by a pause stays whole. */
  private queued: string | null = null
  /** What the last hands-free or Answer-now answer was for, so the same words heard again aren't answered twice. */
  private answered: { words: string; at: number } | null = null
  /**
   * The last utterance checked broke off mid-sentence and got no answer. What is heard next (soon after, however
   * short) is its rest, and the two are checked as one: "explain the difference between TCP and" + "UDP".
   */
  private fragment: { text: string; at: number; parts: number } | null = null
  /** How many utterances the text being checked now was joined from. */
  private parts = 1
  /** Interview mode: "assistant" (app answers) or "interview" (interviewer asks, speaker answers). */
  private interviewMode: InterviewMode = "assistant"
  /** Last text we spoke, to avoid echo/feedback loops. */  private lastSpokenText: string | null = null
  /** Active interview session. */
  private interviewSession: InterviewSession | null = null
  /** Currently presented question awaiting an answer. */
  private currentQuestion: InterviewQuestion | null = null
  /** Answer currently being recorded (from "you" channel). */
  private pendingAnswer: InterviewAnswer | null = null

  constructor(private readonly deps: Deps) {
    super()
  }

  /** A visible reply or screen analysis is running; new asks are ignored until it ends. */
  get isBusy(): boolean {
    return this.busy
  }

  getHistory(): ChatMessage[] {
    return [...this.history]
  }

  clear(): void {
    this.history = []
    this.resetHeard()
    this.emit("cleared")
  }

  /** Toggle between assistant mode (app answers) and interview mode (interviewer asks, speaker answers). */
  switchMode(mode: InterviewMode): void {
    this.interviewMode = mode
    this.interviewSession = null
    this.currentQuestion = null
    this.pendingAnswer = null
    this.queued = null
    this.fragment = null
    this.answered = null
    this.emit("message", { id: newId(), role: "assistant", kind: "text", text: `Interview mode switched to ${mode}.` })
    this.emit("busy", false)
  }

  /** Get current interview state for the UI. */
  getInterviewState(): { mode: InterviewMode; question: InterviewQuestion | null; answers: InterviewAnswer[]; validations: AnswerValidation[] } {
    return {
      mode: this.interviewMode,
      question: this.currentQuestion,
      answers: this.interviewSession?.answers ?? [],
      validations: this.interviewSession?.validations ?? []
    }
  }

  /** Present a question (from interviewer "them" channel or user-typed). */
  async presentQuestion(text: string): Promise<void> {
    if (this.interviewMode !== "interview" && this.interviewMode !== "tutorial") return
    this.currentQuestion = { id: newId(), text, timestamp: Date.now(), channel: "them" }
    if (!this.interviewSession) {
      this.interviewSession = { id: newId(), mode: this.interviewMode, questions: [], answers: [], validations: [], startedAt: Date.now() }
    }
    this.interviewSession.questions.push(this.currentQuestion)
    this.push({ role: "assistant", kind: "text", text: `Question: ${text}` })
  }

  /** Record an answer (from "you" channel). Called when speaker finishes an utterance. */
  async recordAnswer(text: string): Promise<void> {
    if (this.interviewMode === "interview") {
      if (!this.currentQuestion) return
      this.pendingAnswer = { id: newId(), questionId: this.currentQuestion.id, text, timestamp: Date.now(), channel: "you" }
      if (this.interviewSession) {
        this.interviewSession.answers.push(this.pendingAnswer)
      }
      this.push({ role: "user", kind: "auto", text: `Answer: ${text}` })
      await this.validateAnswer(this.pendingAnswer.id)
      return
    }
    // Tutorial mode: treat any utterance as a question and answer with examples
    if (this.interviewMode !== "tutorial") return
    // Skip if this matches recently spoken text (avoid echo/feedback loop)
    if (this.lastSpokenText && wordsOf(text) === wordsOf(this.lastSpokenText)) return
    const question = { id: newId(), text, timestamp: Date.now(), channel: "you" }
    this.currentQuestion = question
    if (!this.interviewSession) {
      this.interviewSession = { id: newId(), mode: "tutorial", questions: [], answers: [], validations: [], startedAt: Date.now() }
    }
    this.interviewSession.questions.push(question)
    this.push({ role: "assistant", kind: "text", text: `Question: ${text}` })
    const ask = `Answer this question with examples:\\n\\nQuestion: ${text}\\n\\n${TUTORIAL_SYSTEM_PROMPT}`
    const message = await this.reply(ask, "auto", { heard: text })
    if (message) {
      this.push({ role: "assistant", kind: "text", text: `Tutorial answer: ${message.text}` })
    }
  }

  /** Validate a pending answer against its question using the LLM. */
  async validateAnswer(answerId: string): Promise<void> {
    if (!this.pendingAnswer || !this.currentQuestion || this.interviewMode !== "interview") return
    const answer = this.pendingAnswer
    const question = this.currentQuestion
    const ask = `Validate this interview answer:\\n\\nQuestion: ${question.text}\\nCandidate's answer: ${answer.text}\\n\\n${INTERVIEW_VALIDATOR_PROMPT.replace("{question}", question.text).replace("{expectedKeyPoints}", "").replace("{answer}", answer.text)}`
    const message = await this.reply(ask, "text", { heard: answer.text })
    if (message) {
      const validation: AnswerValidation = { id: newId(), answerId: answer.id, score: 0, strengths: [], weaknesses: [], missingPoints: [], feedback: message.text, followUpQuestion: undefined }
      if (this.interviewSession) {
        this.interviewSession.validations.push(validation)
      }
      this.pendingAnswer = null
      this.push({ role: "assistant", kind: "text", text: `Validation: ${message.text}` })
    }
  }

  /** Answer a tutorial question with examples (no validation/scoring). */
  async answerTutorialQuestion(answerId: string): Promise<void> {
    if (!this.pendingAnswer || !this.currentQuestion || this.interviewMode !== "tutorial") return
    const answer = this.pendingAnswer
    const question = this.currentQuestion
    const ask = `Answer this question with examples:\\n\\nQuestion: ${question.text}\\nSpeaker's answer: ${answer.text}\\n\\n${TUTORIAL_SYSTEM_PROMPT}`
    const message = await this.reply(ask, "text", { heard: answer.text })
    if (message) {
      this.pendingAnswer = null
      this.push({ role: "assistant", kind: "text", text: `Tutorial answer: ${message.text}` })
    }
  }

  /** Answer a tutorial question heard from "them" channel with examples. */
  async answerTutorialQuestionFromText(text: string): Promise<void> {
    if (this.interviewMode !== "tutorial") return
    // Skip if this matches recently spoken text (avoid echo/feedback loop)
    if (this.lastSpokenText && wordsOf(text) === wordsOf(this.lastSpokenText)) return
    const question = { id: newId(), text, timestamp: Date.now(), channel: "them" }
    this.currentQuestion = question
    if (!this.interviewSession) {
      this.interviewSession = { id: newId(), mode: "tutorial", questions: [], answers: [], validations: [], startedAt: Date.now() }
    }
    this.interviewSession.questions.push(question)
    this.push({ role: "assistant", kind: "text", text: `Question: ${text}` })

    const ask = `Answer this question with examples:\\n\\nQuestion: ${text}\\n\\n${TUTORIAL_SYSTEM_PROMPT}`
    const message = await this.reply(ask, "auto", { heard: text })
    if (message) {
      this.push({ role: "assistant", kind: "text", text: `Tutorial answer: ${message.text}` })
    }
  }

  /** `prompt`, when given, is what the model gets while chat shows `text` (quick actions). */
  async send(text: string, opts: { prompt?: string } = {}): Promise<void> {
    const trimmed = text.trim()
    if (!trimmed || this.busy) return
    this.push({ role: "user", kind: "text", text: trimmed })
    await this.reply(opts.prompt?.trim() || trimmed, "text")
    this.drainSoon()
  }

  /**
   * Hands-free answering, called for every finished utterance while listening. Answers every utterance
   * (except the user's own microphone speech, which is context only). "always" answers every utterance.
   */
  async autoAnswer(utterance: Utterance): Promise<void> {
    if (this.deps.settings.get().autoAnswer === "off" || this.deps.canAutoAnswer?.() === false) return
    // In interview mode: "them" = questions, "you" = answers
    // In tutorial mode: "them" = questions (app answers with examples), "you" = answers with examples
    if (this.interviewMode === "interview" || this.interviewMode === "tutorial") {
      if (utterance.channel === "them") {
        await this.presentQuestion(utterance.text.trim())
        if (this.interviewMode === "tutorial") {
          await this.answerTutorialQuestionFromText(utterance.text.trim())
        }
        return
      }
      if (utterance.channel === "you") {
        await this.recordAnswer(utterance.text.trim())
        return
      }
    }
    if (utterance.channel === "you") return
    const text = utterance.text.trim()
    // A very short utterance is only worth anything as the rest of a half-sentence: one already left unanswered, or one
    // being checked right now (then it waits, and drain() decides once that check is done).
    if (!text || (letterCount(text) < AUTO_ANSWER_MIN_LETTERS && !this.heldFragment())) return
    if (this.justAnswered(text)) return
    this.queued = this.queued ? `${this.queued} ${text}` : text
    await this.drain()
  }

  /** The very words just answered, heard again (said twice, or the same audio transcribed twice): the answer is on screen. */
  private justAnswered(text: string): boolean {
    return Boolean(this.answered && this.answered.words === wordsOf(text) && Date.now() - this.answered.at < REPEAT_WINDOW_MS)
  }

  /** The unanswered half-sentence still waiting for its rest, if it was heard recently enough. */
  private heldFragment(): string | null {
    return this.fragment && Date.now() - this.fragment.at < FRAGMENT_JOIN_MS ? this.fragment.text : null
  }

  /** "Answer now": the last thing heard, always answered. */
  async answerLast(): Promise<boolean> {
    const last = this.deps.session.getLastUtterance()
    if (!last || this.busy) return false
    // What waits to be checked is this utterance or older: answering it now covers it, so it isn't sent again after.
    this.queued = null
    this.fragment = null
    await this.answerUtterance(last.text.trim())
    this.drainSoon()
    return true
  }

  async screenshot(prompt?: string, mode: "general" | "code-fix" = "general"): Promise<ScreenshotResult> {
    if (this.busy) throw new Error(t("Wait for the current answer to finish."))
    this.setBusy(true)
    const restore = this.deps.hideForCapture?.()
    try {
      const shot = await this.deps.capture()
      restore?.()
      const codeFix = mode === "code-fix"
      const visionPrompt = prompt?.trim() || (codeFix ? CODE_FIX_PROMPT : SCREENSHOT_PROMPT)
      const { text, tokens } = await this.deps.llm.vision(shot.base64, visionPrompt, SCREEN_SYSTEM_PROMPT)
      this.push({ role: "assistant", kind: "screenshot", text: text || t("(no description)") })
      return { text, tokens, dimensions: `${shot.width}x${shot.height}` }
    } catch (err) {
      restore?.()
      this.push({ role: "assistant", kind: "error", text: errorText(err) })
      throw err
    } finally {
      this.setBusy(false)
      this.drainSoon()
    }
  }

  /** Check queued utterances one at a time; pauses while a visible reply runs. */
  private async drain(): Promise<void> {
    if (this.draining) return
    this.draining = true
    try {
      while (this.queued && !this.busy) {
        // A half-sentence left unanswered just before is checked together with what followed it.
        const held = this.heldFragment()
        this.parts = held ? (this.fragment?.parts ?? 1) + 1 : 1
        const next: string = held ? `${held} ${this.queued}`.slice(-FRAGMENT_MAX_CHARS) : this.queued
        this.queued = null
        this.fragment = null
        if (this.justAnswered(next) || (!held && letterCount(next) < AUTO_ANSWER_MIN_LETTERS)) continue
        await this.answerUtterance(next)
      }
    } finally {
      this.draining = false
    }
  }

  private drainSoon(): void {
    if (this.queued) void this.drain()
  }

  private async answerUtterance(text: string): Promise<void> {
    const answer = "answer it directly: give the answer itself, ready to say out loud, never advice about how to answer"
    const ask = `Heard in the meeting: "${text}"\n\nThe user wants an answer to this: ${answer}.`
    let message: ChatMessage | null
    try {
      message = await this.reply(ask, "auto", { heard: text })
    } finally {
    }
    if (message) {
      this.answered = { words: wordsOf(text), at: Date.now() }
      this.emit("auto-answer", message)
    }
  }

  /** One LLM turn for auto-answer: always answers, never skips. */
  private async reply(userContent: string, kind: "text" | "auto", opts: { heard?: string } = {}): Promise<ChatMessage | null> {
    // send() has already pushed the user's message; an auto-answer has not pushed anything yet.
    const history = opts.heard === undefined ? this.history.slice(0, -1) : this.history
    // Always use the correct system prompt based on interview mode
    const system = this.interviewMode === "tutorial" ? TUTORIAL_SYSTEM_PROMPT : this.systemPrompt()
    const messages = buildMessages({ system, history, transcript: this.deps.session.transcriptText() })
    messages.push({ role: "user", content: userContent })

    const id = newId()
    this.push({ role: "user", kind: "auto", text: opts.heard ?? "" })
    this.setBusy(true)
    try {
      const { text: reply } = await this.deps.llm.chat(messages, (delta) => {
        this.emit("chunk", { id, text: delta })
      }, "auto")
      return this.push({ id, role: "assistant", kind, text: reply || t("(empty reply)") })
    } catch (err) {
      this.push({ id, role: "assistant", kind: "error", text: errorText(err) })
      console.warn("[auto-answer] failed:", errorText(err))
      return null
    } finally {
      this.setBusy(false)
    }
  }

  /** A new session, or the chat was cleared: nothing heard before counts any more. */
  resetHeard(): void {
    this.queued = null
    this.fragment = null
    this.answered = null
    this.lastSpokenText = null
  }

  private systemPrompt(): string {
    return composeSystemPrompt(this.deps.settings.activePrompt(), this.deps.settings.get(), this.deps.llm.languageInstruction())
  }

  private push(partial: Omit<ChatMessage, "id" | "timestamp"> & { id?: string }): ChatMessage {
    const message: ChatMessage = { id: partial.id ?? newId(), timestamp: Date.now(), ...partial }
    this.history.push(message)
    if (this.history.length > MAX_HISTORY) this.history = this.history.slice(-MAX_HISTORY)
    this.emit("message", message)
    // Track spoken text to avoid echo/feedback loops
    if (message.role === "assistant") {
      this.lastSpokenText = message.text
    }
    return message
  }

  private setBusy(value: boolean): void {
    this.busy = value
    this.emit("busy", value)
  }
}

export interface PromptParts {
  system: string
  history: ChatMessage[]
  transcript: string
}

/** The active prompt plus the user's background notes, the answer layout and length, and the language. */
export function composeSystemPrompt(prompt: Prompt, settings: Pick<Settings, "answerLength">, languageInstruction: string): string {
  const parts = [prompt.content.trim()]
  const notes = prompt.notes?.trim()
  if (notes) parts.push(`Background about the user, use it whenever relevant:\n${notes}`)
  parts.push(ANSWER_FORMAT)
  parts.push(ANSWER_LENGTHS[settings.answerLength]?.instruction ?? ANSWER_LENGTHS.auto.instruction)
  parts.push(languageInstruction)
  return parts.join("\n\n")
}

/** Assemble the LLM message list: system prompt, live-meeting context, recent history. */
export function buildMessages(parts: PromptParts): LlmMessage[] {
  const messages: LlmMessage[] = [{ role: "system", content: parts.system }]

  const transcript = parts.transcript.trim()
  if (transcript) {
    messages.push({
      role: "system",
      content:
        "Live transcript of the meeting the user is in right now (most recent last). Use it as context when relevant:\n" +
        transcript.slice(-TRANSCRIPT_IN_PROMPT)
    })
  }

  for (const m of parts.history.slice(-HISTORY_IN_PROMPT)) {
    if (m.kind === "error") continue
    let content = m.text
    if (m.kind === "screenshot") content = `[Screenshot analysis]\n${m.text}`
    if (m.kind === "auto" && m.role === "user") content = `[Heard in the meeting] ${m.text}`
    messages.push({ role: m.role, content })
  }
  return messages
}

function letterCount(text: string): number {
  return (text.match(/[\p{L}\p{N}]/gu) ?? []).length
}

/** The letters and digits of a text, lower-cased: equal for the same words whatever the punctuation or spacing. */
function wordsOf(text: string): string {
  return (text.toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? []).join(" ")
}

function errorText(err: unknown): string {
  return describeRelayError(err)
}

function newId(): string {
  return `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 7)}`
}
