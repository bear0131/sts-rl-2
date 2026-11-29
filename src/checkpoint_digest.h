#pragma once
#include <array>
#include <stdexcept>
#include <string>
#include <string_view>
#ifdef _WIN32
#include <windows.h>
#include <bcrypt.h>
#else
#include <openssl/evp.h>
#endif

inline std::string sha256(std::string_view input) {
    std::array<unsigned char, 32> bytes{};
#ifdef _WIN32
    BCRYPT_ALG_HANDLE handle{};
    if (BCryptOpenAlgorithmProvider(&handle, BCRYPT_SHA256_ALGORITHM, nullptr, 0) < 0)
        throw std::runtime_error("SHA-256 provider");
    BCRYPT_HASH_HANDLE hash{};
    auto status = BCryptCreateHash(handle, &hash, nullptr, 0, nullptr, 0, 0);
    if (status >= 0)
        status = BCryptHashData(hash, reinterpret_cast<PUCHAR>(const_cast<char *>(input.data())),
                                ULONG(input.size()), 0);
    if (status >= 0)
        status = BCryptFinishHash(hash, bytes.data(), ULONG(bytes.size()), 0);
    if (hash)
        BCryptDestroyHash(hash);
    BCryptCloseAlgorithmProvider(handle, 0);
    if (status < 0)
        throw std::runtime_error("SHA-256 failed");
#else
    unsigned len = 0;
    if (EVP_Digest(input.data(), input.size(), bytes.data(), &len, EVP_sha256(), nullptr) != 1 ||
        len != bytes.size())
        throw std::runtime_error("SHA-256 failed");
#endif
    std::string result;
    constexpr char hex[] = "0123456789abcdef";
    for (auto b : bytes) {
        result.push_back(hex[b >> 4]);
        result.push_back(hex[b & 15]);
    }
    return result;
}
