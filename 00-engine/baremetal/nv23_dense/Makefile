# Pure NASM + ld bare-metal RDNA2 (Navi 23) dense Qwen3 payload linked at 0x400000
NASM   := nasm
LD     := ld
BUILD  := build
RDNA2  := ../../kernels/gfx1032
DENSE  := ../../kernels/sm86/dense
SHARED := ../../../shared
DRV    := ../drivers/amd_navi23

TARGET_DEFINES ?= -DGPU_TARGET_NAVI23
ASM    := $(NASM) -Werror -f elf64 -I. -I.. -I$(RDNA2)/ -I$(DENSE)/ -I$(SHARED)/ -I$(DRV)/

KERNELS := $(addprefix $(RDNA2)/,gemv_q8_kernel.inc gemv_q4k_kernel.inc gemv_q5k_kernel.inc \
           gemv_q6k_kernel.inc gemv_iq4xs_kernel.inc rmsnorm_kernel.inc qkrope_kernel.inc \
           attn_kernel.inc swiglu_kernel.inc argmax_kernel.inc copy_kernel.inc)

OBJS := $(BUILD)/bm_nv23_main.o $(BUILD)/bm_nv23_kfd.o $(BUILD)/gpu_model.o \
        $(BUILD)/kquant_host.o $(BUILD)/gguf_loader.o $(BUILD)/tokenizer_gguf.o \
        $(BUILD)/tokenizer.o $(BUILD)/pretok.o $(BUILD)/math.o

.PHONY: all clean

all: $(BUILD)/nv23_dense_bm.bin

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/bm_nv23_main.o: bm_nv23_main.asm ../gpu_strings.inc $(SHARED)/constants.inc | $(BUILD)
	$(ASM) $(TARGET_DEFINES) -o $@ $<

$(BUILD)/bm_nv23_kfd.o: bm_nv23_kfd.asm $(RDNA2)/kfd_consts.inc $(DRV)/navi23_m3_regs.inc $(DRV)/navi23_mec.inc | $(BUILD)
	$(ASM) $(TARGET_DEFINES) -o $@ $<

$(BUILD)/gpu_model.o: $(RDNA2)/gpu_model.asm $(RDNA2)/rdna2_common.inc $(RDNA2)/kfd_consts.inc $(RDNA2)/rdna_target.inc $(RDNA2)/rdna2.inc $(KERNELS) | $(BUILD)
	$(ASM) -o $@ $<

$(BUILD)/kquant_host.o: $(RDNA2)/kquant_host.asm | $(BUILD)
	$(ASM) -o $@ $<

$(BUILD)/gguf_loader.o: $(DENSE)/gguf_loader.asm | $(BUILD)
	$(ASM) -DRDNA2 -o $@ $<

$(BUILD)/tokenizer_gguf.o: $(DENSE)/tokenizer_gguf.asm | $(BUILD)
	$(ASM) -o $@ $<

$(BUILD)/tokenizer.o: $(SHARED)/tokenizer.asm $(SHARED)/constants.inc | $(BUILD)
	$(ASM) -DBARE_METAL -o $@ $<

$(BUILD)/pretok.o: $(SHARED)/pretok.asm $(SHARED)/unicode.inc | $(BUILD)
	(cd $(SHARED) && $(NASM) -Werror -f elf64 -o $(CURDIR)/$@ pretok.asm)

$(BUILD)/math.o: $(SHARED)/math.asm | $(BUILD)
	$(ASM) -DAVX1=1 -o $@ $<

$(BUILD)/nv23_dense_bm.elf: bm_nv23_dense.ld $(OBJS)
	$(LD) -static -nostdlib -z noexecstack -T bm_nv23_dense.ld -o $@ $(OBJS)
	nm $@ | grep -E " (__bss_end|bm_nv23_entry)"

$(BUILD)/nv23_dense_bm.bin: $(BUILD)/nv23_dense_bm.elf
	objcopy -O binary $< $@
	ls -lh $@

clean:
	rm -rf $(BUILD)
