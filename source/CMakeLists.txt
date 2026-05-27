cmake_minimum_required(VERSION 3.10)
project(mwdlp VERSION 0.1.0 LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

# ===== Build type =====
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# ===== Git version info =====
find_package(Git QUIET)
if(GIT_FOUND)
    execute_process(
        COMMAND ${GIT_EXECUTABLE} rev-parse --short HEAD
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/..
        OUTPUT_VARIABLE MWDLP_GIT_COMMIT
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    execute_process(
        COMMAND ${GIT_EXECUTABLE} branch --show-current
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/..
        OUTPUT_VARIABLE MWDLP_GIT_BRANCH
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    execute_process(
        COMMAND ${GIT_EXECUTABLE} log -1 --format=%cd --date=short
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/..
        OUTPUT_VARIABLE MWDLP_GIT_DATE
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
else()
    set(MWDLP_GIT_COMMIT "unknown")
    set(MWDLP_GIT_BRANCH "unknown")
    set(MWDLP_GIT_DATE "unknown")
endif()

configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/git_version.h.in
    ${CMAKE_BINARY_DIR}/git_version.h
    @ONLY
)

# ===== SIMD detection =====
option(MWDLP_ENABLE_AVX "Enable AVX/AVX2 SIMD" ON)
option(MWDLP_ENABLE_NEON "Enable NEON SIMD" ON)
option(MWDLP_ENABLE_SCALAR "Enable scalar fallback" ON)

# ===== Compiler flags =====
if(MSVC)
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} /W3")
    set(CMAKE_C_FLAGS_RELEASE "${CMAKE_C_FLAGS_RELEASE} /O2 /fp:fast")
    set(CMAKE_C_FLAGS_DEBUG "${CMAKE_C_FLAGS_DEBUG} /Zi /Od")
    if(MWDLP_ENABLE_AVX)
        set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} /arch:AVX2")
    endif()
else()
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -Wall -Wextra -Wno-unused-parameter")
    set(CMAKE_C_FLAGS_RELEASE "${CMAKE_C_FLAGS_RELEASE} -O3 -ffast-math")
    set(CMAKE_C_FLAGS_DEBUG "${CMAKE_C_FLAGS_DEBUG} -g -O0")

    # AVX/AVX2 detection
    if(MWDLP_ENABLE_AVX)
        include(CheckCCompilerFlag)
        check_c_compiler_flag("-mavx2" COMPILER_SUPPORTS_AVX2)
        check_c_compiler_flag("-mavx" COMPILER_SUPPORTS_AVX)
        if(COMPILER_SUPPORTS_AVX2)
            set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -mavx2 -mfma")
        elseif(COMPILER_SUPPORTS_AVX)
            set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -mavx")
        endif()
    endif()

    # NEON detection (ARM)
    if(MWDLP_ENABLE_NEON)
        check_c_compiler_flag("-mfpu=neon" COMPILER_SUPPORTS_NEON)
        if(COMPILER_SUPPORTS_NEON)
            set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -mfpu=neon")
        endif()
    endif()
endif()

# ===== Source files =====
set(MWDLP_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/nnet.c
    ${CMAKE_CURRENT_SOURCE_DIR}/nnet_data.c
    ${CMAKE_CURRENT_SOURCE_DIR}/model.c
)

set(MWDLP_HEADERS
    ${CMAKE_CURRENT_SOURCE_DIR}/arch.h
    ${CMAKE_CURRENT_SOURCE_DIR}/vec_scalar.h
    ${CMAKE_CURRENT_SOURCE_DIR}/vec_avx.h
    ${CMAKE_CURRENT_SOURCE_DIR}/vec_neon.h
    ${CMAKE_CURRENT_SOURCE_DIR}/nnet.h
    ${CMAKE_CURRENT_SOURCE_DIR}/nnet_data.h
    ${CMAKE_CURRENT_SOURCE_DIR}/model_config.h
    ${CMAKE_CURRENT_SOURCE_DIR}/model.h
    ${CMAKE_CURRENT_SOURCE_DIR}/mwdlp.h
)

# ===== Shared library =====
add_library(mwdlp SHARED ${MWDLP_SOURCES})

target_include_directories(mwdlp PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_BINARY_DIR}
)

# ===== Export symbols =====
target_compile_definitions(mwdlp PRIVATE MWDLP_EXPORTS)

# ===== Windows-specific =====
if(WIN32)
    set_target_properties(mwdlp PROPERTIES
        WINDOWS_EXPORT_ALL_SYMBOLS OFF
        OUTPUT_NAME "mwdlp"
        PREFIX ""
    )
else()
    set_target_properties(mwdlp PROPERTIES
        OUTPUT_NAME "mwdlp"
        VERSION ${PROJECT_VERSION}
        SOVERSION 0
        PREFIX "lib"
    )
endif()

# ===== Link math library on Unix =====
if(UNIX)
    target_link_libraries(mwdlp m)
endif()

# ===== Install =====
include(GNUInstallDirs)

install(TARGETS mwdlp
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

install(FILES ${MWDLP_HEADERS}
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/mwdlp
)
