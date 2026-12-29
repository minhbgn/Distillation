# Qwen3-VL speed tests · 29 December 2026

On ten video questions, the best 8-bit version of our 2B model took about 190 seconds, compared with 193 seconds for BF16. It saved about 1.3 GiB of GPU memory on the longest video, but it missed our 2% speed target in both runs. The small time saving came from the part that processes the video, which still used BF16, so we cannot credit it to the 8-bit calculations.

In a separate text test, the 8-bit version of the larger 8B model processed a long input about 6% faster than BF16. It was slower on average during the next 32 steps, so the whole text test took about 20% longer. We still need to find out whether the larger model can answer short video questions faster.

I propose timing only the work needed to return an answer, testing how answer length affects speed, and comparing both versions in an optimized inference engine. Would it be more useful to focus on faster short answers or on fitting longer videos into the available GPU memory?
