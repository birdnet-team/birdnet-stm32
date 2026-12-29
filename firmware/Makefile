GCC_PATH ?=
TARGET = Project
BUILD_CONF ?= N6-DK
OPT = -Os -g3

# Model config — set to generate app_config.h / app_labels.h from JSON.
MODEL_CONFIG ?= ../checkpoints/best_model_model_config.json
LABELS_FILE  ?=

# --- Paths
# ST Edge AI Core root (the folder holding Middlewares/ and Projects/), e.g. <install>/4.1; an X-CUBE-AI 10.2
# root works too. See docs/platforms/stm32n6/firmware/building.md.
XCUBE_AI_DIR ?= $(HOME)/STEdgeAI/4.1
MIDDLEWARES_PATH = $(XCUBE_AI_DIR)/Middlewares/ST
ATONN_RT_PATH = $(MIDDLEWARES_PATH)/AI/Npu/ll_aton
# The prebuilt runtime is named after the tool version (NetworkRuntime1020 for 10.2, 1210 for 4.1).
NETWORK_RUNTIME_LIB ?= $(firstword $(wildcard $(MIDDLEWARES_PATH)/AI/Lib/GCC/ARMCortexM55/NetworkRuntime*_CM55_GCC.a))
# Board drivers: shared under Applications/Drivers from ST Edge AI Core 4.0, inside the example projects before.
APPS_PATH = $(XCUBE_AI_DIR)/Projects/STM32N6570-DK/Applications
DRIVERS_PATH := $(if $(wildcard $(APPS_PATH)/Drivers/BSP),$(APPS_PATH)/Drivers,$(APPS_PATH)/NPU_Validation/Drivers)
BSP_PATH = $(DRIVERS_PATH)/BSP
CMSIS_PATH = $(DRIVERS_PATH)/CMSIS
N6_DRIVER_PATH := $(if $(wildcard $(APPS_PATH)/Drivers/STM32N6xx_HAL_Driver),$(APPS_PATH)/Drivers/STM32N6xx_HAL_Driver,$(APPS_PATH)/SNS/Drivers/STM32N6xx_HAL_Driver)
DK_DRIVER_PATH = $(BSP_PATH)/STM32N6570-DK

# --- Sources
ATONN_SOURCES += $(ATONN_RT_PATH)/ll_aton.c
ATONN_SOURCES += $(ATONN_RT_PATH)/ll_aton_cipher.c
ATONN_SOURCES += $(ATONN_RT_PATH)/ll_aton_dbgtrc.c
ATONN_SOURCES += $(ATONN_RT_PATH)/ll_aton_debug.c
ATONN_SOURCES += $(ATONN_RT_PATH)/ll_aton_lib.c
ATONN_SOURCES += $(ATONN_RT_PATH)/ll_aton_lib_sw_operators.c
ATONN_SOURCES += $(ATONN_RT_PATH)/ll_aton_rt_main.c
ATONN_SOURCES += $(ATONN_RT_PATH)/ll_aton_runtime.c
ATONN_SOURCES += $(ATONN_RT_PATH)/ll_aton_util.c
ATONN_SOURCES += $(ATONN_RT_PATH)/ll_sw_float.c
ATONN_SOURCES += $(ATONN_RT_PATH)/ll_sw_integer.c
ATONN_SOURCES += $(ATONN_RT_PATH)/ecloader.c

DRIVER_SOURCES += $(N6_DRIVER_PATH)/Src/stm32n6xx_hal.c
DRIVER_SOURCES += $(N6_DRIVER_PATH)/Src/stm32n6xx_hal_bsec.c
DRIVER_SOURCES += $(N6_DRIVER_PATH)/Src/stm32n6xx_hal_cacheaxi.c
DRIVER_SOURCES += $(N6_DRIVER_PATH)/Src/stm32n6xx_hal_cortex.c
DRIVER_SOURCES += $(N6_DRIVER_PATH)/Src/stm32n6xx_hal_gpio.c
DRIVER_SOURCES += $(N6_DRIVER_PATH)/Src/stm32n6xx_hal_i2c.c
DRIVER_SOURCES += $(N6_DRIVER_PATH)/Src/stm32n6xx_hal_i2c_ex.c
DRIVER_SOURCES += $(N6_DRIVER_PATH)/Src/stm32n6xx_hal_pwr.c
DRIVER_SOURCES += $(N6_DRIVER_PATH)/Src/stm32n6xx_hal_pwr_ex.c
DRIVER_SOURCES += $(N6_DRIVER_PATH)/Src/stm32n6xx_hal_rcc.c
DRIVER_SOURCES += $(N6_DRIVER_PATH)/Src/stm32n6xx_hal_rcc_ex.c
DRIVER_SOURCES += $(N6_DRIVER_PATH)/Src/stm32n6xx_hal_rif.c
DRIVER_SOURCES += $(N6_DRIVER_PATH)/Src/stm32n6xx_hal_uart.c
DRIVER_SOURCES += $(N6_DRIVER_PATH)/Src/stm32n6xx_hal_uart_ex.c
DRIVER_SOURCES += $(N6_DRIVER_PATH)/Src/stm32n6xx_hal_xspi.c

C_SOURCES += Src/main.c
C_SOURCES += Src/stm32n6xx_it.c
C_SOURCES += Src/system_clock_config.c
C_SOURCES += Src/misc_toolbox.c
C_SOURCES += Src/npu_cache.c
C_SOURCES += Src/mcu_cache.c
C_SOURCES += Src/sysmem.c
C_SOURCES += Src/syscalls.c
# The compiled network (stedgeai generate) and its C name: "Default" from 10.2, "network" from 4.x.
NETWORK_C ?= network.c
C_SOURCES += $(NETWORK_C)
NN_NAME_FOUND := $(shell sed -n 's/.*LL_ATON_Input_Buffers_Info_\([A-Za-z0-9_]*\).*/\1/p' $(NETWORK_C) 2>/dev/null | head -1)
APP_NN_NAME ?= $(if $(NN_NAME_FOUND),$(NN_NAME_FOUND),Default)
C_SOURCES += $(ATONN_SOURCES)
C_SOURCES += $(DRIVER_SOURCES)
C_SOURCES += $(BSP_PATH)/STM32N6570-DK/stm32n6570_discovery.c
C_SOURCES += $(DK_DRIVER_PATH)/stm32n6570_discovery_xspi.c
C_SOURCES += $(BSP_PATH)/Components/aps256xx/aps256xx.c
C_SOURCES += $(BSP_PATH)/Components/mx66uw1g45g/mx66uw1g45g.c
C_SOURCES += Drivers/HAL_SD/stm32n6xx_hal_sd.c
C_SOURCES += Drivers/HAL_SD/stm32n6xx_ll_sdmmc.c
C_SOURCES += Drivers/stm32n6570_discovery_sd.c
FATFS_PATH = FatFs
C_SOURCES += Src/wav_reader.c
C_SOURCES += Src/audio_stft.c
C_SOURCES += Src/sd_handler.c
C_SOURCES += Src/audio_mel.c
CMSIS_DSP = Drivers/CMSIS-DSP
C_SOURCES += $(CMSIS_DSP)/Source/TransformFunctions/arm_rfft_fast_f32.c
C_SOURCES += $(CMSIS_DSP)/Source/TransformFunctions/arm_rfft_fast_init_f32.c
C_SOURCES += $(CMSIS_DSP)/Source/TransformFunctions/arm_cfft_f32.c
C_SOURCES += $(CMSIS_DSP)/Source/TransformFunctions/arm_cfft_init_f32.c
C_SOURCES += $(CMSIS_DSP)/Source/TransformFunctions/arm_cfft_radix8_f32.c
C_SOURCES += $(CMSIS_DSP)/Source/TransformFunctions/arm_bitreversal2.c
C_SOURCES += $(CMSIS_DSP)/Source/CommonTables/arm_common_tables.c
C_SOURCES += $(CMSIS_DSP)/Source/CommonTables/arm_const_structs.c
C_SOURCES += $(CMSIS_DSP)/Source/CommonTables/arm_mve_tables.c
C_SOURCES += $(CMSIS_DSP)/Source/ComplexMathFunctions/arm_cmplx_mag_f32.c
C_SOURCES += Drivers/$(FATFS_PATH)/ff.c
C_SOURCES += Drivers/$(FATFS_PATH)/diskio.c
C_SOURCES += Drivers/$(FATFS_PATH)/ff_gen_drv.c
C_SOURCES += Drivers/$(FATFS_PATH)/sd_diskio.c

ASM_SOURCES = startup_stm32n657xx.s
C_SOURCES += $(CMSIS_PATH)/Device/ST/STM32N6xx/Source/Templates/system_stm32n6xx_fsbl.c

PREFIX = arm-none-eabi-

ifdef GCC_PATH
CC = $(GCC_PATH)/$(PREFIX)gcc
AS = $(GCC_PATH)/$(PREFIX)gcc -x assembler-with-cpp
CP = $(GCC_PATH)/$(PREFIX)objcopy
SZ = $(GCC_PATH)/$(PREFIX)size
else
CC = $(PREFIX)gcc
AS = $(PREFIX)gcc -x assembler-with-cpp
CP = $(PREFIX)objcopy
SZ = $(PREFIX)size
endif
HEX = $(CP) -O ihex
BIN = $(CP) -O binary -S

CPU = -mcpu=cortex-m55
# auto: the Cortex-M55's FPU plus Helium (MVE), which CMSIS-DSP's FFT uses.
FPU = -mfpu=auto
FLOAT-ABI = -mfloat-abi=hard
MCU = $(CPU) -mthumb $(FPU) $(FLOAT-ABI) -mcmse

C_DEFS = -DSTM32N657xx -DUSE_HAL_DRIVER -DCORE_CM55 -DSECURE=1 -DCPU_IN_SECURE_STATE -DUSE_UART_BAUDRATE=921600 -DUSE_OVERDRIVE=0 -DLL_ATON_PLATFORM=LL_ATON_PLAT_STM32N6 -DLL_ATON_OSAL=LL_ATON_OSAL_BARE_METAL -DLL_ATON_RT_MODE=LL_ATON_RT_ASYNC -DLL_ATON_EB_DBG_INFO -DLL_ATON_DBG_BUFFER_INFO_EXCLUDED=1 -DLL_ATON_SW_FALLBACK=1 -DARM_MATH_HELIUM
C_DEFS += -DAPP_NN_NAME=$(APP_NN_NAME)

C_INCLUDES += -IInc -I. -I$(dir $(NETWORK_C)) -IDrivers/FatFs -IConfig -IDrivers
C_INCLUDES += -I$(CMSIS_DSP)/Include -I$(CMSIS_DSP)/PrivateInclude
C_INCLUDES += -I$(CMSIS_PATH)/Core/Include
C_INCLUDES += -I$(CMSIS_PATH)/Device/ST/STM32N6xx/Include
C_INCLUDES += -I$(CMSIS_PATH)/Device/ST/STM32N6xx/Include/Templates
C_INCLUDES += -I$(N6_DRIVER_PATH)/Inc
C_INCLUDES += -I$(N6_DRIVER_PATH)/Inc/Legacy
# Our SD driver headers: after the HAL's with ST Edge AI Core 4.x (its own SD headers match its device header),
# before them with X-CUBE-AI 10.2 (its SD headers do not match our SD sources).
ifeq ($(wildcard $(APPS_PATH)/Drivers/BSP),)
C_INCLUDES := -IDrivers/HAL_SD $(C_INCLUDES)
else
C_INCLUDES += -IDrivers/HAL_SD
endif
C_INCLUDES += -I$(DK_DRIVER_PATH)
C_INCLUDES += -I$(ATONN_RT_PATH)
C_INCLUDES += -I$(MIDDLEWARES_PATH)/AI/Inc
# NPU device headers: Devices/STM32N6XX up to 10.2, Devices/STM32N6xx from ST Edge AI Core 4.1.
NPU_DEVICE_PATH := $(firstword $(wildcard $(MIDDLEWARES_PATH)/AI/Npu/Devices/STM32N6XX $(MIDDLEWARES_PATH)/AI/Npu/Devices/STM32N6xx))
C_INCLUDES += -I$(NPU_DEVICE_PATH)

# CMSIS-DSP's Helium code relies on implicit vector conversions under GCC.
CFLAGS = $(MCU) $(C_DEFS) $(C_INCLUDES) $(OPT) -Wall -fdata-sections -ffunction-sections -flax-vector-conversions

ASFLAGS = $(MCU) $(OPT) -Wall -fdata-sections -ffunction-sections

LDSCRIPT = STM32N657xx.ld
LDFLAGS = $(MCU) -specs=nano.specs -T$(LDSCRIPT) -Wl,-Map=$(BUILD_DIR)/$(TARGET).map,--cref -Wl,--gc-sections $(NETWORK_RUNTIME_LIB)

BUILD_DIR = build

all: $(BUILD_DIR)/$(TARGET).elf $(BUILD_DIR)/$(TARGET).hex $(BUILD_DIR)/$(TARGET).bin

OBJECTS = $(addprefix $(BUILD_DIR)/,$(notdir $(C_SOURCES:.c=.o)))
vpath %.c $(sort $(dir $(C_SOURCES)))
OBJECTS += $(addprefix $(BUILD_DIR)/,$(notdir $(ASM_SOURCES:.s=.o)))
vpath %.s $(sort $(dir $(ASM_SOURCES)))

$(BUILD_DIR)/%.o: %.c Makefile | $(BUILD_DIR)
	@mkdir -p $(dir $@)
	$(CC) -c $(CFLAGS) -Wa,-a,-ad,-alms=$(BUILD_DIR)/$(notdir $(<:.c=.lst)) $< -o $@

# The network gets its own rule: a NETWORK_C elsewhere must win over a network.c in this directory.
$(BUILD_DIR)/$(notdir $(NETWORK_C:.c=.o)): $(NETWORK_C) Makefile | $(BUILD_DIR)
	@mkdir -p $(dir $@)
	$(CC) -c $(CFLAGS) -Wa,-a,-ad,-alms=$(BUILD_DIR)/$(notdir $(<:.c=.lst)) $< -o $@

$(BUILD_DIR)/%.o: %.s Makefile | $(BUILD_DIR)
	@mkdir -p $(dir $@)
	$(AS) -c $(CFLAGS) $< -o $@

$(BUILD_DIR)/$(TARGET).elf: $(OBJECTS) Makefile
	$(CC) $(OBJECTS) $(LDFLAGS) -o $@
	$(SZ) $@

$(BUILD_DIR)/%.hex: $(BUILD_DIR)/%.elf | $(BUILD_DIR)
	$(HEX) $< $@

$(BUILD_DIR)/%.bin: $(BUILD_DIR)/%.elf | $(BUILD_DIR)
	$(BIN) $< $@

$(BUILD_DIR):
	mkdir -p $@

# --- Generate app_config.h and app_labels.h from model_config.json ----------
configure:
	python3 gen_app_config.py $(MODEL_CONFIG) $(LABELS_FILE)

clean:
	-rm -fR $(BUILD_DIR)
