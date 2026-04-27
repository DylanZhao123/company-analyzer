# -*- coding: utf-8 -*-
"""
Perplexity API Client for company analysis with web search.
Supports rate limiting, retry logic, and cost tracking.
"""

import time
import json
from typing import Optional, Dict, Any, List
from dataclasses import dataclass

try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False
    print("[WARNING] requests not available. Install with: pip install requests")


@dataclass
class TokenUsage:
    """Track token usage for cost estimation."""
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def add(self, input_tokens: int, output_tokens: int):
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens

    def estimate_cost(self, price_per_request: float = 0.01) -> float:
        """Estimate cost in USD based on Perplexity API pricing."""
        # Perplexity 通常按请求计费，这里使用估算值
        return (self.input_tokens + self.output_tokens) / 1000 * price_per_request


class RateLimiter:
    """Simple rate limiter with sliding window."""

    def __init__(self, requests_per_minute: int = 20):
        self.requests_per_minute = requests_per_minute
        self.request_times: List[float] = []

    def wait_if_needed(self):
        """Wait if rate limit would be exceeded."""
        now = time.time()
        window_start = now - 60

        # Remove old requests outside the window
        self.request_times = [t for t in self.request_times if t > window_start]

        # Check if we need to wait
        if len(self.request_times) >= self.requests_per_minute:
            # Wait until oldest request exits the window
            wait_time = self.request_times[0] - window_start + 0.1
            if wait_time > 0:
                time.sleep(wait_time)

        # Record this request
        self.request_times.append(time.time())


class PerplexityClient:
    """Perplexity API client with rate limiting and cost tracking."""

    # API endpoint
    API_URL = "https://api.perplexity.ai/chat/completions"

    # Retry settings
    MAX_RETRIES = 3
    BASE_RETRY_DELAY = 2.0

    def __init__(
        self,
        api_key: str,
        model: str = "sonar",
        rate_limit_per_minute: int = 20,
        daily_limit: int = 1000,
    ):
        """
        Initialize Perplexity client.

        Args:
            api_key: Perplexity API key
            model: Model name (default: "sonar" - supports web search)
                   Valid models: "sonar", "sonar-pro", "sonar-reasoning" (check Perplexity docs)
            rate_limit_per_minute: Maximum requests per minute
            daily_limit: Maximum requests per day
        """
        if not HAS_REQUESTS:
            raise ImportError(
                "requests not available. "
                "Install with: pip install requests"
            )

        self.api_key = api_key
        self.model_name = model
        self.daily_limit = daily_limit

        # Rate limiting
        self.rate_limiter = RateLimiter(rate_limit_per_minute)

        # Usage tracking
        self.token_usage = TokenUsage()
        self.request_count = 0
        self._daily_count = 0
        self._daily_reset_time = time.time()

    def _check_daily_limit(self) -> bool:
        """Check and reset daily limit if needed."""
        now = time.time()
        # Reset daily count after 24 hours
        if now - self._daily_reset_time > 86400:
            self._daily_count = 0
            self._daily_reset_time = now

        return self._daily_count < self.daily_limit

    def analyze_batch_with_search(
        self,
        prompt: str,
        timeout: float = 120.0,
    ) -> Optional[str]:
        """
        Analyze with web search enabled (Perplexity natively supports web search).

        Args:
            prompt: The prompt to analyze
            timeout: Request timeout in seconds

        Returns:
            Raw text response, or None on failure
        """
        if not self._check_daily_limit():
            print(f"[PerplexityClient] Daily limit reached ({self.daily_limit})")
            return None

        # Rate limiting
        self.rate_limiter.wait_if_needed()

        # Retry loop
        for attempt in range(self.MAX_RETRIES):
            try:
                headers = {
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                }

                payload = {
                    "model": self.model_name,
                    "messages": [
                        {
                            "role": "system",
                            "content": "You are a helpful assistant that provides accurate, structured information based on web search results."
                        },
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ],
                    "temperature": 0.3,
                    "max_tokens": 16384,  # large limit to accommodate full batch responses
                }

                response = requests.post(
                    self.API_URL,
                    headers=headers,
                    json=payload,
                    timeout=timeout
                )

                # Update counters
                self.request_count += 1
                self._daily_count += 1

                if response.status_code == 200:
                    result = response.json()
                    
                    # Extract response text
                    if "choices" in result and len(result["choices"]) > 0:
                        choice = result["choices"][0]
                        content = choice["message"]["content"]
                        
                        finish_reason = choice.get("finish_reason", "")
                        if finish_reason == "length":
                            print(f"[WARNING] Response truncated (finish_reason=length) — consider increasing max_tokens or simplifying the prompt", flush=True)

                        if "usage" in result:
                            usage = result["usage"]
                            self.token_usage.add(
                                input_tokens=usage.get("prompt_tokens", 0),
                                output_tokens=usage.get("completion_tokens", 0),
                            )
                            output_tokens = usage.get("completion_tokens", 0)
                            if output_tokens >= 15000:
                                print(f"[WARNING] Output tokens near limit ({output_tokens}/16384) — response may be truncated", flush=True)

                        return content
                    else:
                        print(f"[PerplexityClient] Unexpected response format: {result}")
                        return None
                else:
                    error_msg = f"HTTP {response.status_code}: {response.text[:200]}"
                    
                    # Rate limit error - wait and retry
                    if response.status_code == 429:
                        delay = self.BASE_RETRY_DELAY * (2 ** attempt)
                        print(f"[PerplexityClient] Rate limited, waiting {delay:.1f}s...")
                        time.sleep(delay)
                        continue
                    
                    # Other errors
                    if attempt < self.MAX_RETRIES - 1:
                        time.sleep(self.BASE_RETRY_DELAY)
                        continue
                    
                    print(f"[PerplexityClient] Error: {error_msg}")
                    return None

            except requests.exceptions.Timeout:
                if attempt < self.MAX_RETRIES - 1:
                    print(f"[PerplexityClient] Timeout, retrying...")
                    time.sleep(self.BASE_RETRY_DELAY)
                    continue
                print(f"[PerplexityClient] Timeout after {self.MAX_RETRIES} attempts")
                return None

            except Exception as e:
                error_msg = str(e)
                if attempt < self.MAX_RETRIES - 1:
                    time.sleep(self.BASE_RETRY_DELAY)
                    continue
                print(f"[PerplexityClient] Error: {error_msg[:100]}")
                return None

        return None

    def analyze_batch_raw(
        self,
        prompt: str,
        timeout: float = 60.0,
    ) -> Optional[str]:
        """
        Analyze without web search (for batch processing of structured data).
        This method is similar to analyze_batch_with_search but doesn't require web search.

        Args:
            prompt: The prompt to analyze
            timeout: Request timeout in seconds

        Returns:
            Raw text response, or None on failure
        """
        if not self._check_daily_limit():
            print(f"[PerplexityClient] Daily limit reached ({self.daily_limit})")
            return None

        # Rate limiting
        self.rate_limiter.wait_if_needed()

        # Retry loop
        for attempt in range(self.MAX_RETRIES):
            try:
                headers = {
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                }

                payload = {
                    "model": self.model_name,
                    "messages": [
                        {
                            "role": "system",
                            "content": "You are a helpful assistant that provides accurate, structured information."
                        },
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ],
                    "temperature": 0.3,
                    "max_tokens": 8192,
                }

                response = requests.post(
                    self.API_URL,
                    headers=headers,
                    json=payload,
                    timeout=timeout
                )

                # Update counters
                self.request_count += 1
                self._daily_count += 1

                if response.status_code == 200:
                    result = response.json()
                    
                    # Extract response text
                    if "choices" in result and len(result["choices"]) > 0:
                        choice = result["choices"][0]
                        content = choice["message"]["content"]
                        
                        finish_reason = choice.get("finish_reason", "")
                        if finish_reason == "length":
                            print(f"[WARNING] Response truncated (finish_reason=length) — consider increasing max_tokens or simplifying the prompt", flush=True)

                        if "usage" in result:
                            usage = result["usage"]
                            self.token_usage.add(
                                input_tokens=usage.get("prompt_tokens", 0),
                                output_tokens=usage.get("completion_tokens", 0),
                            )
                            output_tokens = usage.get("completion_tokens", 0)
                            if output_tokens >= 15000:
                                print(f"[WARNING] Output tokens near limit ({output_tokens}/16384) — response may be truncated", flush=True)

                        return content
                    else:
                        print(f"[PerplexityClient] Unexpected response format: {result}")
                        return None
                else:
                    error_msg = f"HTTP {response.status_code}: {response.text[:200]}"
                    
                    # Rate limit error - wait and retry
                    if response.status_code == 429:
                        delay = self.BASE_RETRY_DELAY * (2 ** attempt)
                        print(f"[PerplexityClient] Rate limited, waiting {delay:.1f}s...")
                        time.sleep(delay)
                        continue
                    
                    # Other errors
                    if attempt < self.MAX_RETRIES - 1:
                        time.sleep(self.BASE_RETRY_DELAY)
                        continue
                    
                    print(f"[PerplexityClient] Error: {error_msg}")
                    return None

            except requests.exceptions.Timeout:
                if attempt < self.MAX_RETRIES - 1:
                    print(f"[PerplexityClient] Timeout, retrying...")
                    time.sleep(self.BASE_RETRY_DELAY)
                    continue
                print(f"[PerplexityClient] Timeout after {self.MAX_RETRIES} attempts")
                return None

            except Exception as e:
                error_msg = str(e)
                if attempt < self.MAX_RETRIES - 1:
                    time.sleep(self.BASE_RETRY_DELAY)
                    continue
                print(f"[PerplexityClient] Error: {error_msg[:100]}")
                return None

        return None

    @property
    def stats(self) -> Dict[str, Any]:
        """Get client statistics."""
        return {
            "model": self.model_name,
            "request_count": self.request_count,
            "daily_count": self._daily_count,
            "daily_limit": self.daily_limit,
            "input_tokens": self.token_usage.input_tokens,
            "output_tokens": self.token_usage.output_tokens,
            "estimated_cost_usd": self.token_usage.estimate_cost(),
        }

    def print_stats(self):
        """Print usage statistics."""
        stats = self.stats
        print("\n" + "=" * 40)
        print("Perplexity API Usage Statistics")
        print("=" * 40)
        print(f"  Model: {stats['model']}")
        print(f"  Requests: {stats['request_count']}")
        print(f"  Daily usage: {stats['daily_count']}/{stats['daily_limit']}")
        print(f"  Input tokens: {stats['input_tokens']:,}")
        print(f"  Output tokens: {stats['output_tokens']:,}")
        print(f"  Estimated cost: ${stats['estimated_cost_usd']:.4f}")
        print("=" * 40)

