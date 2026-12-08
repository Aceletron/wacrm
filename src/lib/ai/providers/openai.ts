import { AiError, type ProviderResult } from '../types'
import { MAX_OUTPUT_TOKENS } from '../defaults'
import {
  mergeConsecutive,
  normalizeUsage,
  providerHttpError,
  toNetworkError,
  type ProviderArgs,
} from './shared'
import { getT } from '@/lib/i18n/translate'

const t = getT('LibErrors')

const OPENAI_URL = 'https://api.openai.com/v1/chat/completions'

interface OpenAiResponse {
  choices?: { message?: { content?: string } }[]
  usage?: {
    prompt_tokens?: number
    completion_tokens?: number
    total_tokens?: number
  }
}

function resolveEndpoint(apiKey: string): { url: string; label: string; isOpenAi: boolean } {
  if (apiKey.startsWith('gsk_')) {
    return { url: 'https://api.groq.com/openai/v1/chat/completions', label: 'Groq', isOpenAi: false }
  }
  if (apiKey.startsWith('AIza') || apiKey.startsWith('AQ.')) {
    return { url: 'https://generativelanguage.googleapis.com/v1beta/openai/chat/completions', label: 'Gemini', isOpenAi: false }
  }
  if (apiKey.startsWith('sk-or-')) {
    return { url: 'https://openrouter.ai/api/v1/chat/completions', label: 'OpenRouter', isOpenAi: false }
  }
  if (apiKey.startsWith('nvapi-')) {
    return { url: 'https://integrate.api.nvidia.com/v1/chat/completions', label: 'NVIDIA', isOpenAi: false }
  }
  return { url: OPENAI_URL, label: 'OpenAI', isOpenAi: true }
}

function isRetryableStatus(status: number): boolean {
  return status === 402 || status === 429 || status >= 500
}

async function callSingleProvider(
  args: ProviderArgs,
  apiKey: string,
  model: string,
): Promise<{ ok: true; result: ProviderResult } | { ok: false; retryable: boolean; error: unknown }> {
  const { systemPrompt, messages, timeoutMs } = args
  const { url, label, isOpenAi } = resolveEndpoint(apiKey)

  let res: Response
  try {
    res = await fetch(url, {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${apiKey}`,
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        model,
        messages: [
          { role: 'system', content: systemPrompt },
          ...mergeConsecutive(messages),
        ],
        ...(isOpenAi
          ? { max_completion_tokens: MAX_OUTPUT_TOKENS }
          : { max_tokens: MAX_OUTPUT_TOKENS }),
      }),
      signal: AbortSignal.timeout(timeoutMs),
    })
  } catch (err) {
    return { ok: false, retryable: true, error: toNetworkError(err) }
  }

  if (!res.ok) {
    return {
      ok: false,
      retryable: isRetryableStatus(res.status),
      error: await providerHttpError(label, res),
    }
  }

  const data = (await res.json().catch(() => null)) as OpenAiResponse | null
  const text = data?.choices?.[0]?.message?.content
  if (!text || typeof text !== 'string' || !text.trim()) {
    return {
      ok: false,
      retryable: true,
      error: new AiError(t('ai.emptyResponse', { provider: label }), {
        code: 'empty_response',
      }),
    }
  }
  const usage = normalizeUsage({
    prompt: data?.usage?.prompt_tokens,
    completion: data?.usage?.completion_tokens,
    total: data?.usage?.total_tokens,
  })
  return { ok: true, result: { text, usage } }
}

export async function generateOpenAi(args: ProviderArgs): Promise<ProviderResult> {
  const candidates: { apiKey: string; model: string }[] = [
    { apiKey: args.apiKey, model: args.model },
  ]

  if (process.env.AI_FALLBACK_1_KEY && process.env.AI_FALLBACK_1_MODEL) {
    candidates.push({
      apiKey: process.env.AI_FALLBACK_1_KEY,
      model: process.env.AI_FALLBACK_1_MODEL,
    })
  }
  if (process.env.AI_FALLBACK_2_KEY && process.env.AI_FALLBACK_2_MODEL) {
    candidates.push({
      apiKey: process.env.AI_FALLBACK_2_KEY,
      model: process.env.AI_FALLBACK_2_MODEL,
    })
  }
  if (process.env.AI_FALLBACK_3_KEY && process.env.AI_FALLBACK_3_MODEL) {
    candidates.push({
      apiKey: process.env.AI_FALLBACK_3_KEY,
      model: process.env.AI_FALLBACK_3_MODEL,
    })
  }

  let lastError: unknown
  for (let i = 0; i < candidates.length; i++) {
    const attempt = await callSingleProvider(args, candidates[i].apiKey, candidates[i].model)
    if (attempt.ok) return attempt.result
    lastError = attempt.error
    if (!attempt.retryable) throw attempt.error
  }

  throw lastError
}