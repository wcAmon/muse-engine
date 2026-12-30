NVCC ?= nvcc
CXX  ?= g++
ARCH := -gencode arch=compute_120a,code=sm_120a
EXTRA ?=
NVFLAGS := -O3 -std=c++17 $(ARCH) $(EXTRA) --compiler-options "-O3 -march=native -Wall -Wno-unused-function"
B := build
H := $(wildcard src/*.h) src/k_mm.inc
CORE := $(addprefix $(B)/,k_mm_1.o k_mm_2.o k_mm_3.o k_mm_4.o k_mm_5.o k_mm_6.o k_mm_7.o k_mm_8.o k_attn.o k_kv.o k_misc.o k_head.o k_draft.o model.o draft.o engine.o k_vit.o k_mm_v.o vision.o)
.SECONDARY:
all: $(B)/muse-server
$(B)/muse-server: $(B)/server.o $(CORE) ; $(NVCC) $(NVFLAGS) -o $@ $^ -lcuda
$(B)/%.o: src/%.cu $(H) ; @mkdir -p $(B); $(NVCC) $(NVFLAGS) -c -o $@ $<
$(B)/%: tests/%.cu $(CORE) ; $(NVCC) $(NVFLAGS) -o $@ $(filter-out %.h,$^) -lcuda -lnvidia-ml
# 這兩個測試把注意力換成 f32 精確版（tests/exact_attn.h）
WRAP := $(addprefix -Xlinker --wrap=,_Z8op_qprepPKtiRK5KVRefliPK6float2PhPtP11CUstream_st _Z7op_attnR8AttnArgsP11CUstream_st _Z11op_attn_outRK8AttnArgsPKtPhPfiP11CUstream_st)
$(B)/test_exact $(B)/test_attr: NVFLAGS += $(WRAP)
$(B)/test_exact $(B)/test_attr: tests/exact_attn.h
# 只用 CPU 的測試（不載入模型）；fuzz_image 帶 ASan／UBSan
CPUTESTS := $(addprefix $(B)/,test_tok test_chat test_schema test_image tok)
$(CPUTESTS): $(B)/%: tests/%.cpp $(H) ; @mkdir -p $(B); $(CXX) -O2 -std=c++17 -Wall -Wno-misleading-indentation -pthread -o $@ $<
$(B)/fuzz_image: tests/fuzz_image.cpp $(H) ; @mkdir -p $(B); $(CXX) -O1 -g -std=c++17 -fsanitize=address,undefined -fno-sanitize-recover=all -Wno-misleading-indentation -pthread -o $@ $<
# tests：編譯所有測試與量測程式；test：編譯並執行全部正確性檢查（要空出 GPU，約兩分鐘）
tests: $(addprefix $(B)/,$(basename $(notdir $(wildcard tests/*.cu tests/*.cpp))))
test: ; python3 scripts/test_all.py
clean: ; rm -rf $(B)
.PHONY: all tests test clean
