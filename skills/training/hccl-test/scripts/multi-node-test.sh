#!/bin/bash
#
# HCCL Multi-Node Test Script - 多机测试完整流程
# Usage: ./multi-node-test.sh --nodes <ip1,ip2,...> --npus <n> [options]
# Example: ./multi-node-test.sh --nodes 175.99.1.2,175.99.1.3 --npus 8 --mode full
#
# A5 / Ascend 950 (CANN 9.2.x): pass --socket-ifname and --ops all; see SKILL.md.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HCCL_TEST_DIR="${INSTALL_DIR:-/usr/local/Ascend/ascend-toolkit/latest}/tools/hccl_test"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m'

log_info() { echo -e "${GREEN}[INFO]${NC} $1"; }
log_warn() { echo -e "${YELLOW}[WARN]${NC} $1"; }
log_error() { echo -e "${RED}[ERROR]${NC} $1"; }
log_test() { echo -e "${BLUE}[TEST]${NC} $1"; }
log_step() { echo -e "${CYAN}[STEP]${NC} $1"; }

# 默认配置
NODES=""
NPUS=8
MODE="quick"  # quick 或 full
MPI_TYPE="mpich"
SSH_USER="root"
CANN_PATH="/usr/local/Ascend/ascend-toolkit/latest"
SKIP_CHECK=false
# 由现场填写：训练网网卡名 / 算子清单 / 数据量档位
HCCL_SOCKET_IFNAME="${HCCL_SOCKET_IFNAME:-}"
OPS="all_reduce,all_gather,broadcast,alltoall,reduce_scatter"
DATA_ARGS=""

show_help() {
    cat << EOF
HCCL Multi-Node Test Script

一键执行多机 HCCL 测试，包含前置检查、测试执行和结果汇总。

Usage: $0 --nodes <ip1,ip2,...> --npus <n> [options]

Required Arguments:
    --nodes <ip1,ip2,...>    节点 IP 列表（逗号分隔）
    --npus <n>               每节点 NPU 数量

Options:
    --mode <quick|full>      测试模式 (默认: quick)
                               quick: 快速连通性测试 (-b 8K -e 64M)
                               full: 完整性能测试 (-b 8K -e 1G)
    --mpi-type <mpich|openmpi>  MPI 类型 (默认: mpich)
    --ssh-user <user>        SSH 登录用户 (默认: root)
    --cann-path <path>       CANN 安装路径
    --socket-ifname <name>   训练网网卡名，导出为 HCCL_SOCKET_IFNAME（A5 多机建议指定）
    --ops <list>             逗号分隔算子名，默认 5 个核心算子；
                               传 all 使用 A5 实测 11 算子（须先核对 bin/）
    --data-args <args>       自定义 -b/-e/-f/-i 参数，覆盖 --mode
    --skip-check              跳过前置检查
    -h, --help                显示帮助信息

Examples:
    # 快速连通性测试（双机 16 卡）
    $0 --nodes 175.99.1.2,175.99.1.3 --npus 8

    # 完整性能测试
    $0 --nodes 175.99.1.2,175.99.1.3 --npus 8 --mode full

    # 使用 Open MPI
    $0 --nodes 175.99.1.2,175.99.1.3 --npus 8 --mpi-type openmpi

    # 跳过前置检查（已知环境正常）
    $0 --nodes 175.99.1.2,175.99.1.3 --npus 8 --mode full --skip-check

    # A5 多机：全量 11 算子，1K~1G，指定训练网网卡
    $0 --nodes <node1_ip>,<node2_ip>,<node3_ip>,<node4_ip> --npus 8 \
       --ops all --data-args "-b 1K -e 1G -f 2" --socket-ifname <iface>
EOF
}

parse_args() {
    while [[ $# -gt 0 ]]; do
        case $1 in
            --nodes)
                NODES="$2"
                shift 2
                ;;
            --npus)
                NPUS="$2"
                shift 2
                ;;
            --mode)
                MODE="$2"
                shift 2
                ;;
            --mpi-type)
                MPI_TYPE="$2"
                shift 2
                ;;
            --ssh-user)
                SSH_USER="$2"
                shift 2
                ;;
            --cann-path)
                CANN_PATH="$2"
                shift 2
                ;;
            --skip-check)
                SKIP_CHECK=true
                shift
                ;;
            --socket-ifname)
                HCCL_SOCKET_IFNAME="$2"
                shift 2
                ;;
            --ops)
                OPS="$2"
                shift 2
                ;;
            --data-args)
                DATA_ARGS="$2"
                shift 2
                ;;
            -h|--help)
                show_help
                exit 0
                ;;
            *)
                log_error "未知参数: $1"
                show_help
                exit 1
                ;;
        esac
    done
    
    # 验证必需参数
    if [[ -z "$NODES" ]]; then
        log_error "错误: 必须指定 --nodes 参数"
        show_help
        exit 1
    fi
    
    if [[ -z "$NPUS" ]]; then
        log_error "错误: 必须指定 --npus 参数"
        show_help
        exit 1
    fi
}

# 设置 MPI 环境
setup_mpi_env() {
    if [[ "$MPI_TYPE" == "mpich" ]]; then
        export MPI_HOME="${MPI_HOME:-/usr/local/mpich}"
        export PATH="$MPI_HOME/bin:$PATH"
    else
        export MPI_HOME="${MPI_HOME:-/usr/local/openmpi}"
        export PATH="$MPI_HOME/bin:$PATH"
    fi
    export INSTALL_DIR="$CANN_PATH"
    export LD_LIBRARY_PATH="$MPI_HOME/lib:${CANN_PATH}/lib64:${LD_LIBRARY_PATH:-}"

    # 多机建链必需：A5 / Ascend950 / CANN 9.2.x 实测，缺失会导致全 rank
    # 失败（hccl interface return err ... retcode: 4）。网卡名与路径按现场核对。
    export ASCEND_DIR="$CANN_PATH"
    export HCCL_SOCKET_FAMILY="AF_INET"
    export HCCL_HOST_SOCKET_PORT_RANGE="auto"
    export HCCL_DFS_CONFIG="task_exception:off,inconsistent_check:off"
    export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-1800}"
    export HCCL_EXEC_TIMEOUT="${HCCL_EXEC_TIMEOUT:-200}"
    export ASCEND_GLOBAL_EVENT_ENABLE="1"
    export ASCEND_GLOBAL_LOG_LEVEL="3"
    export HCCL_BUFFSIZE="${HCCL_BUFFSIZE:-2048}"
    if [[ -z "$HCCL_SOCKET_IFNAME" ]]; then
        log_warn "未指定 --socket-ifname；多机建链可能走错网卡，请按现场核对"
    else
        export HCCL_SOCKET_IFNAME
    fi
    if (( NPUS > 0 )); then
        export ASCEND_RT_VISIBLE_DEVICES="$(seq -s, 0 $((NPUS - 1)))"
    fi
}

# 执行前置检查
run_pre_check() {
    if [[ "$SKIP_CHECK" == true ]]; then
        log_warn "跳过前置检查"
        return 0
    fi
    
    log_step "执行前置检查..."
    
    # 解析节点列表
    IFS=',' read -ra NODE_ARRAY <<< "$NODES"
    
    # 调用前置检查脚本
    if [[ -f "$SCRIPT_DIR/pre-test-check.sh" ]]; then
        SSH_USER="$SSH_USER" CANN_PATH="$CANN_PATH" "$SCRIPT_DIR/pre-test-check.sh" "${NODE_ARRAY[@]}"
        if [[ $? -ne 0 ]]; then
            log_error "前置检查失败，请解决错误后重试"
            exit 1
        fi
    else
        log_warn "前置检查脚本不存在，跳过"
    fi
}

# 创建 hostfile
create_hostfile() {
    log_step "创建 hostfile..."
    
    IFS=',' read -ra NODE_ARRAY <<< "$NODES"
    
    local hostfile="/tmp/hccl_hostfile_$$"
    > "$hostfile"
    
    for node in "${NODE_ARRAY[@]}"; do
        if [[ "$MPI_TYPE" == "mpich" ]]; then
            echo "$node:$NPUS" >> "$hostfile"
        else
            # Open MPI 格式需要主机名
            local hostname=$(ssh -o StrictHostKeyChecking=no ${SSH_USER}@$node "hostname" 2>/dev/null || echo "$node")
            echo "$hostname slots=$NPUS" >> "$hostfile"
        fi
    done
    
    echo "$hostfile"
}

# 清理残余进程
cleanup_residual() {
    log_warn "将在所有节点执行 pkill -9 清理残余进程；请确认节点上无业务进程"
    log_step "清理残余进程..."
    
    IFS=',' read -ra NODE_ARRAY <<< "$NODES"
    local total_npus=$((${#NODE_ARRAY[@]} * NPUS))
    
    local hostfile=$(create_hostfile)
    
    if [[ "$MPI_TYPE" == "mpich" ]]; then
        mpirun -f "$hostfile" -n $total_npus pkill -9 -f "all_reduce_test|all_gather_test|mpirun" 2>/dev/null || true
    else
        mpirun --hostfile "$hostfile" -n $total_npus pkill -9 -f "all_reduce_test|all_gather_test|openmpi" 2>/dev/null || true
    fi
    
    sleep 2
    log_info "残余进程清理完成"
}

# 运行单个测试
run_test() {
    local test_name="$1"
    local test_binary="$2"
    local extra_args="${3:-}"
    
    log_test "正在测试: $test_name"
    
    IFS=',' read -ra NODE_ARRAY <<< "$NODES"
    local total_npus=$((${#NODE_ARRAY[@]} * NPUS))
    local hostfile=$(create_hostfile)
    
    # 自定义数据量优先；否则按 quick/full 两档
    local data_args="$DATA_ARGS"
    if [[ -z "$data_args" ]]; then
        if [[ "$MODE" == "full" ]]; then
            data_args="-b 8K -e 1G -f 2"
        else
            data_args="-b 8K -e 64M -f 2"
        fi
    fi

    local cmd
    if [[ "$MPI_TYPE" == "mpich" ]]; then
        cmd="mpirun -f $hostfile -n $total_npus $HCCL_TEST_DIR/bin/$test_binary -p $NPUS $data_args $extra_args"
    else
        cmd="mpirun --prefix $MPI_HOME --hostfile $hostfile -x LD_LIBRARY_PATH -x HCCL_SOCKET_FAMILY -x HCCL_SOCKET_IFNAME --allow-run-as-root -n $total_npus $HCCL_TEST_DIR/bin/$test_binary -p $NPUS $data_args $extra_args"
    fi

    local log_file="/tmp/hccl_${test_name}_$$.log"

    # 修正原脚本 2&<1 笔误；stderr 必须进日志，否则建链失败信息会丢失
    if $cmd > "$log_file" 2>&1; then
        # 用解析器做判定，不再用 grep -qE "(success|NULL)" 把 NULL 当通过
        local parsed
        parsed="$(python3 "$SCRIPT_DIR/parse-hccl-result.py" "$log_file" --json 2>/dev/null || true)"
        local rows v_failed v_null v_passed max_bw
        rows="$(printf '%s' "$parsed" | python3 -c 'import sys,json; d=json.load(sys.stdin); print(len(d["rows"]))' 2>/dev/null || echo 0)"
        v_failed="$(printf '%s' "$parsed" | python3 -c 'import sys,json; d=json.load(sys.stdin); print(d["verdict"]["failed"])' 2>/dev/null || echo 0)"
        v_null="$(printf '%s' "$parsed" | python3 -c 'import sys,json; d=json.load(sys.stdin); print(d["verdict"]["null"])' 2>/dev/null || echo 0)"
        v_passed="$(printf '%s' "$parsed" | python3 -c 'import sys,json; d=json.load(sys.stdin); print(str(d["verdict"]["passed"]).lower())' 2>/dev/null || echo false)"
        max_bw="$(printf '%s' "$parsed" | python3 -c 'import sys,json; d=json.load(sys.stdin); print("%.4f" % max(r["alg_bandwidth"] for r in d["rows"]))' 2>/dev/null || echo N/A)"

        if [[ "$rows" -gt 0 && "$v_passed" == "true" ]]; then
            log_info "✅ $test_name 通过 ($rows 行, 最高带宽: ${max_bw} GB/s)"
            return 0
        elif [[ "$rows" -gt 0 ]]; then
            log_warn "⚠️  $test_name 需复核 (failed=$v_failed NULL=$v_null, 最高带宽: ${max_bw} GB/s)"
            return 1
        else
            log_warn "⚠️  $test_name 无可解析结果（输出格式与解析器不匹配？）"
            return 1
        fi
    else
        log_error "❌ $test_name 失败"
        log_error "   日志: $log_file"
        return 1
    fi
}

# 运行所有测试
run_all_tests() {
    log_step "开始 HCCL 测试 (模式: $MODE)..."
    
    local passed=0
    local failed=0
    
    cd "$HCCL_TEST_DIR"

    # 算子清单可配置；all 为 A5 现场实测的 11 算子全量（执行前核对 bin/）
    local op_list="$OPS"
    if [[ "$op_list" == "all" ]]; then
        op_list="all_gather,all_gatherv,all_reduce,alltoall,alltoallvc,alltoallv,broadcast,reduce_scatter,reduce_scatterv,reduce,scatter"
    fi
    IFS=',' read -ra OP_ARRAY <<< "$op_list"

    for op in "${OP_ARRAY[@]}"; do
        op="$(echo "$op" | tr -d ' ')"
        [[ -z "$op" ]] && continue
        local binary="${op}_test"
        if [[ ! -x "$HCCL_TEST_DIR/bin/$binary" ]]; then
            log_warn "跳过 $op：bin/$binary 不存在（按现场清单核对）"
            continue
        fi
        # 非归约类算子不传 -o；传了也只会被工具告警忽略
        local extra="-d fp32"
        case "$op" in
            all_reduce|reduce|reduce_scatter|reduce_scatterv) extra="-d fp32 -o sum" ;;
        esac
        # 用赋值形式自增：set -e 下 ((passed++)) 从 0 起会返回退出码 1，
        # 导致第一个算子通过后整个脚本提前终止（多算子全量测试尤甚）。
        if run_test "$binary" "$binary" "$extra"; then
            passed=$((passed + 1))
        else
            failed=$((failed + 1))
        fi
    done
    
    # 输出汇总
    echo ""
    echo "=========================================="
    echo "测试汇总"
    echo "=========================================="
    echo -e "${GREEN}通过: $passed${NC}"
    echo -e "${RED}失败: $failed${NC}"
    
    if [[ $failed -eq 0 ]]; then
        echo -e "${GREEN}✅ 所有测试通过！${NC}"
        return 0
    else
        echo -e "${YELLOW}⚠️ 部分测试失败，请检查日志文件: /tmp/hccl_*_$$.log${NC}"
        return 1
    fi
}

# 输出测试配置信息
show_config() {
    log_step "测试配置"
    
    IFS=',' read -ra NODE_ARRAY <<< "$NODES"
    local total_npus=$((${#NODE_ARRAY[@]} * NPUS))
    
    echo "  节点列表: ${NODES}"
    echo "  每节点 NPU: $NPUS"
    echo "  总 NPU 数: $total_npus"
    echo "  测试模式: $MODE"
    echo "  MPI 类型: $MPI_TYPE"
    echo "  HCCL Test 路径: $HCCL_TEST_DIR"
    echo "  算子清单: $OPS"
    echo "  网卡名: ${HCCL_SOCKET_IFNAME:-<未指定，按现场核对>}"

    if [[ -n "$DATA_ARGS" ]]; then
        echo "  数据量参数: $DATA_ARGS"
    elif [[ "$MODE" == "full" ]]; then
        echo "  数据量范围: 8K ~ 1G"
    else
        echo "  数据量范围: 8K ~ 64M"
    fi
    echo ""
    echo "  提示：带宽是否达标需现场基线；check_result 为 NULL 不判通过。"
}

# 主函数
main() {
    parse_args "$@"
    setup_mpi_env
    
    echo "=========================================="
    echo "HCCL Multi-Node Test"
    echo "=========================================="
    echo ""
    
    show_config
    run_pre_check
    cleanup_residual
    run_all_tests
}

main "$@"
