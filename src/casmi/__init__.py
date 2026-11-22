"""CASMI: candidate ranking for small-molecule MS/MS."""

from casmi import compile_cache

# Every process stamps the persistent compile cache entries it uses, whichever site compiles (`casmi.compile_cache`).
compile_cache.track()
