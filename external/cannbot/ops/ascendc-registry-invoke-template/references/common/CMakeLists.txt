# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

# CANNBot-DSL operator project built through OpKit.
#
# common/publish_opkit.py publishes an OpKit package (generated ACLNN Host
# sources + device binaries + the OpKit runtime).  This project only has to
# turn that package into libcust_opapi.so; no hand-written ACLNN glue remains.

cmake_minimum_required(VERSION 3.19)
project(dsl_opkit LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT DSL_WORK_DIR)
    message(FATAL_ERROR "Use the operator project build.sh")
endif()
set(OPKIT_PACKAGE "${DSL_WORK_DIR}/opkit")
if(NOT EXISTS "${OPKIT_PACKAGE}/package.json")
    message(FATAL_ERROR "missing OpKit package at ${OPKIT_PACKAGE}; run bash build.sh")
endif()

# runtime/ defines opkit::runtime and requires the DirectInvoke opbase inputs
# (CANN_ROOT, OPBASE_INCLUDE_DIR, OPBASE_LIBRARY) plus nlohmann/json headers.
add_subdirectory("${OPKIT_PACKAGE}/runtime" "${CMAKE_BINARY_DIR}/opkit_runtime")
add_subdirectory("${OPKIT_PACKAGE}/aclnn/${DSL_MODULE}" "${CMAKE_BINARY_DIR}/opkit_${DSL_MODULE}")

add_library(cust_opapi SHARED)
target_link_libraries(cust_opapi PRIVATE operator_${DSL_OPERATOR} opkit::runtime)
set_target_properties(cust_opapi PROPERTIES
    OUTPUT_NAME cust_opapi
    LIBRARY_OUTPUT_DIRECTORY "${DSL_WORK_DIR}/lib"
    CXX_VISIBILITY_PRESET default
)
