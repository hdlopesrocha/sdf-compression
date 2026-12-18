#pragma once
#include <cstdio>
#include <cstdarg>
#include <string>
#include <mutex>

namespace sdfc {

enum class LogLevel { Debug = 0, Info = 1, Warn = 2, Error = 3 };

inline LogLevel& logLevel() { static LogLevel lvl = LogLevel::Info; return lvl; }

inline void logMsg(LogLevel lvl, const char* fmt, ...) {
    if ((int)lvl < (int)logLevel()) return;
    static std::mutex m;
    std::lock_guard<std::mutex> lk(m);
    const char* tag = "INFO";
    switch (lvl) {
        case LogLevel::Debug: tag = "DEBUG"; break;
        case LogLevel::Info: tag = "INFO"; break;
        case LogLevel::Warn: tag = "WARN"; break;
        case LogLevel::Error: tag = "ERROR"; break;
    }
    std::fprintf(stderr, "[%s] ", tag);
    va_list ap;
    va_start(ap, fmt);
    std::vfprintf(stderr, fmt, ap);
    va_end(ap);
    std::fprintf(stderr, "\n");
}

#define LOGD(...) ::sdfc::logMsg(::sdfc::LogLevel::Debug, __VA_ARGS__)
#define LOGI(...) ::sdfc::logMsg(::sdfc::LogLevel::Info, __VA_ARGS__)
#define LOGW(...) ::sdfc::logMsg(::sdfc::LogLevel::Warn, __VA_ARGS__)
#define LOGE(...) ::sdfc::logMsg(::sdfc::LogLevel::Error, __VA_ARGS__)

} // namespace sdfc
