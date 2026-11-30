"""Capability-gated Windows EMI energy telemetry."""

from __future__ import annotations

import ctypes
import logging
import sys
from typing import Any, Callable, Protocol
import uuid

from .models import RunTelemetry, TelemetryStatus


LOGGER = logging.getLogger("automl.telemetry")
_EMI_INTERFACE_GUID = "{45BD8344-7ED6-49CF-A440-C276C933B053}"
_EMI_VERSION_V1 = 1
_EMI_VERSION_V2 = 2
_EMI_PACKAGE_CHANNEL = "RAPL_Package0_PKG"
_EMI_UNIT_PICO_WATT_HOURS = 0
_PICO_WATT_HOURS_PER_WATT_HOUR = 1_000_000_000_000
_EMI_IOCTL_VERSION = 0x00224000
_EMI_IOCTL_METADATA_SIZE = 0x00224004
_EMI_IOCTL_METADATA = 0x00224008
_EMI_IOCTL_MEASUREMENT = 0x0022400C


class _EnergyCounterReader(Protocol):
	source: str
	scope: str

	def open(self) -> None: ...

	def read_energy_pwh(self) -> int: ...

	def close(self) -> None: ...


class _WindowsEmiCounterReader:
	"""Read the Intel RAPL package counter from a validated Windows EMI device."""

	source = "windows_emi_v2"

	def __init__(self) -> None:
		self._handle: int | None = None
		self.scope = "unavailable"
		self._kernel32: Any = None
		self._setupapi: Any = None
		self._version: int | None = None
		self._channels: list[tuple[str, int]] = []
		self._package_channel_index: int | None = None
		self._provider = "Windows EMI provider"

	def open(self) -> None:
		if sys.platform != "win32":
			raise OSError("Windows EMI is only available on Windows.")

		from ctypes import wintypes

		class Guid(ctypes.Structure):
			_fields_ = [
				("data1", ctypes.c_uint32),
				("data2", ctypes.c_uint16),
				("data3", ctypes.c_uint16),
				("data4", ctypes.c_uint8 * 8),
			]

		class DeviceInterfaceData(ctypes.Structure):
			_fields_ = [
				("cb_size", wintypes.DWORD),
				("interface_class_guid", Guid),
				("flags", wintypes.DWORD),
				("reserved", ctypes.c_void_p),
			]

		class DeviceInfoData(ctypes.Structure):
			_fields_ = [
				("cb_size", wintypes.DWORD),
				("class_guid", Guid),
				("dev_inst", wintypes.DWORD),
				("reserved", ctypes.c_void_p),
			]

		interface_guid = Guid()
		uuid_fields = uuid.UUID(_EMI_INTERFACE_GUID.strip("{}")).fields
		interface_guid.data1 = uuid_fields[0]
		interface_guid.data2 = uuid_fields[1]
		interface_guid.data3 = uuid_fields[2]
		interface_guid.data4[:] = uuid.UUID(_EMI_INTERFACE_GUID.strip("{}")).bytes[8:]

		self._kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
		self._setupapi = ctypes.WinDLL("setupapi", use_last_error=True)
		setup_get_class_devs = self._setupapi.SetupDiGetClassDevsW
		setup_get_class_devs.argtypes = [
			ctypes.POINTER(Guid),
			wintypes.LPCWSTR,
			wintypes.HWND,
			wintypes.DWORD,
		]
		setup_get_class_devs.restype = wintypes.HANDLE
		setup_enum_interfaces = self._setupapi.SetupDiEnumDeviceInterfaces
		setup_enum_interfaces.argtypes = [
			wintypes.HANDLE,
			ctypes.POINTER(DeviceInfoData),
			ctypes.POINTER(Guid),
			wintypes.DWORD,
			ctypes.POINTER(DeviceInterfaceData),
		]
		setup_enum_interfaces.restype = wintypes.BOOL
		setup_get_detail = self._setupapi.SetupDiGetDeviceInterfaceDetailW
		setup_get_detail.argtypes = [
			wintypes.HANDLE,
			ctypes.POINTER(DeviceInterfaceData),
			ctypes.c_void_p,
			wintypes.DWORD,
			ctypes.POINTER(wintypes.DWORD),
			ctypes.POINTER(DeviceInfoData),
		]
		setup_get_detail.restype = wintypes.BOOL
		setup_destroy = self._setupapi.SetupDiDestroyDeviceInfoList
		setup_destroy.argtypes = [wintypes.HANDLE]
		setup_destroy.restype = wintypes.BOOL

		info_set = setup_get_class_devs(
			ctypes.byref(interface_guid),
			None,
			None,
			0x2 | 0x10,
		)
		if info_set == wintypes.HANDLE(-1).value:
			raise ctypes.WinError(ctypes.get_last_error())
		try:
			device_path = self._first_device_path(
				info_set,
				interface_guid,
				DeviceInterfaceData,
				setup_enum_interfaces,
				setup_get_detail,
				wintypes,
			)
		finally:
			setup_destroy(info_set)
		if device_path is None:
			raise OSError("No Windows EMI device interface is available.")

		create_file = self._kernel32.CreateFileW
		create_file.argtypes = [
			wintypes.LPCWSTR,
			wintypes.DWORD,
			wintypes.DWORD,
			ctypes.c_void_p,
			wintypes.DWORD,
			wintypes.DWORD,
			wintypes.HANDLE,
		]
		create_file.restype = wintypes.HANDLE
		handle = create_file(device_path, 0x80000000, 0x1 | 0x2, None, 3, 0x80, None)
		if handle == wintypes.HANDLE(-1).value:
			raise ctypes.WinError(ctypes.get_last_error())
		self._handle = handle
		self._validate_metadata()

	def _first_device_path(
		self,
		info_set: int,
		interface_guid: ctypes.Structure,
		interface_data_type: type[ctypes.Structure],
		enum_interfaces: Any,
		get_detail: Any,
		wintypes: Any,
	) -> str | None:
		index = 0
		while True:
			interface_data = interface_data_type()
			interface_data.cb_size = ctypes.sizeof(interface_data_type)
			if not enum_interfaces(
				info_set,
				None,
				ctypes.byref(interface_guid),
				index,
				ctypes.byref(interface_data),
			):
				error_code = ctypes.get_last_error()
				if error_code == 259:
					return None
				raise ctypes.WinError(error_code)

			required_size = wintypes.DWORD()
			get_detail(
				info_set,
				ctypes.byref(interface_data),
				None,
				0,
				ctypes.byref(required_size),
				None,
			)
			if not required_size.value:
				raise OSError("Windows EMI returned an invalid device-path size.")
			detail_buffer = ctypes.create_string_buffer(required_size.value)
			detail_size = 8 if ctypes.sizeof(ctypes.c_void_p) == 8 else 6
			ctypes.cast(detail_buffer, ctypes.POINTER(wintypes.DWORD))[0] = detail_size
			if get_detail(
				info_set,
				ctypes.byref(interface_data),
				detail_buffer,
				required_size,
				ctypes.byref(required_size),
				None,
			):
				return ctypes.wstring_at(ctypes.addressof(detail_buffer) + 4)
			error_code = ctypes.get_last_error()
			if error_code not in {2, 5, 1167}:
				raise ctypes.WinError(error_code)
			index += 1

	def _device_io_control(self, code: int, output_size: int) -> bytes:
		from ctypes import wintypes

		if self._handle is None or self._kernel32 is None:
			raise OSError("Windows EMI device is not open.")
		device_io_control = self._kernel32.DeviceIoControl
		device_io_control.argtypes = [
			wintypes.HANDLE,
			wintypes.DWORD,
			ctypes.c_void_p,
			wintypes.DWORD,
			ctypes.c_void_p,
			wintypes.DWORD,
			ctypes.POINTER(wintypes.DWORD),
			ctypes.c_void_p,
		]
		device_io_control.restype = wintypes.BOOL
		output = ctypes.create_string_buffer(output_size)
		bytes_returned = wintypes.DWORD()
		success = device_io_control(
			self._handle,
			code,
			None,
			0,
			output,
			output_size,
			ctypes.byref(bytes_returned),
			None,
		)
		if not success:
			raise ctypes.WinError(ctypes.get_last_error())
		if bytes_returned.value < output_size:
			raise OSError("Windows EMI returned an incomplete response.")
		return output.raw[:output_size]

	def _validate_metadata(self) -> None:
		version_data = self._device_io_control(_EMI_IOCTL_VERSION, ctypes.sizeof(ctypes.c_uint16))
		version = int.from_bytes(version_data, byteorder="little")
		if version not in {_EMI_VERSION_V1, _EMI_VERSION_V2}:
			raise OSError(f"Unsupported Windows EMI interface version: {version}.")

		size_data = self._device_io_control(
			_EMI_IOCTL_METADATA_SIZE,
			ctypes.sizeof(ctypes.c_uint32),
		)
		metadata_size = int.from_bytes(size_data, byteorder="little")
		minimum_size = 4 + (16 * 2 * 2) + 2 + 2 if version == _EMI_VERSION_V1 else 68
		if not minimum_size <= metadata_size <= 1024 * 1024:
			raise OSError("Windows EMI returned an invalid metadata size.")
		metadata = self._device_io_control(_EMI_IOCTL_METADATA, metadata_size)
		self._version = version
		if version == _EMI_VERSION_V1:
			self._parse_v1_metadata(metadata)
		else:
			self._parse_v2_metadata(metadata)
		package_indexes = [
			index
			for index, (channel_name, _) in enumerate(self._channels)
			if channel_name == _EMI_PACKAGE_CHANNEL
		]
		if len(package_indexes) != 1:
			raise OSError(
				f"Windows EMI does not expose exactly one {_EMI_PACKAGE_CHANNEL} channel."
			)
		self._package_channel_index = package_indexes[0]
		self.source = f"windows_emi_v{version}"
		self.scope = (
			f"Intel RAPL package-domain counter ({_EMI_PACKAGE_CHANNEL}) from "
			f"{self._provider} via "
			f"Windows EMI V{version}; not process-level or whole-laptop/outlet energy."
		)

	def _parse_v1_metadata(self, metadata: bytes) -> None:
		minimum_size = 4 + (16 * 2 * 2) + 2 + 2
		if len(metadata) < minimum_size:
			raise OSError("Windows EMI V1 returned truncated metadata.")
		unit = int.from_bytes(metadata[:4], byteorder="little")
		if unit != _EMI_UNIT_PICO_WATT_HOURS:
			raise OSError(f"Unsupported Windows EMI measurement unit: {unit}.")
		name_size_offset = minimum_size - 2
		name_size = int.from_bytes(metadata[name_size_offset : name_size_offset + 2], "little")
		name_offset = minimum_size
		if (
			name_size <= 2
			or name_size % 2
			or name_offset + name_size != len(metadata)
		):
			raise OSError("Windows EMI V1 returned an invalid metered-hardware name.")
		try:
			metered_name = metadata[name_offset : name_offset + name_size].decode("utf-16-le")
		except UnicodeDecodeError as error:
			raise OSError("Windows EMI V1 returned malformed hardware-name metadata.") from error
		metered_name = metered_name.rstrip("\x00")
		if not metered_name or "\x00" in metered_name:
			raise OSError("Windows EMI V1 did not identify valid metered hardware.")
		self._channels = [(metered_name, unit)]

	def _parse_v2_metadata(self, metadata: bytes) -> None:
		if len(metadata) < 68:
			raise OSError("Windows EMI V2 returned truncated metadata.")
		try:
			oem = metadata[:32].decode("utf-16-le").rstrip("\x00")
			model = metadata[32:64].decode("utf-16-le").rstrip("\x00")
		except UnicodeDecodeError as error:
			raise OSError("Windows EMI V2 returned malformed provider metadata.") from error
		channel_count = int.from_bytes(metadata[66:68], "little")
		if not oem or not model or channel_count == 0:
			raise OSError("Windows EMI V2 returned incomplete provider or channel metadata.")
		if channel_count > (len(metadata) - 68) // 8:
			raise OSError("Windows EMI V2 channel count exceeds the metadata size.")
		self._provider = f"{oem} {model}"

		channels: list[tuple[str, int]] = []
		offset = 68
		for _ in range(channel_count):
			if offset + 6 > len(metadata):
				raise OSError("Windows EMI V2 returned a truncated channel header.")
			unit = int.from_bytes(metadata[offset : offset + 4], "little")
			name_size = int.from_bytes(metadata[offset + 4 : offset + 6], "little")
			offset += 6
			end = offset + name_size
			if name_size < 2 or name_size % 2 or end > len(metadata):
				raise OSError("Windows EMI V2 returned an invalid channel-name size.")
			try:
				name = metadata[offset:end].decode("utf-16-le").rstrip("\x00")
			except UnicodeDecodeError as error:
				raise OSError("Windows EMI V2 returned malformed channel-name metadata.") from error
			if not name or "\x00" in name:
				raise OSError("Windows EMI V2 returned an invalid channel name.")
			if unit != _EMI_UNIT_PICO_WATT_HOURS:
				raise OSError(f"Unsupported Windows EMI measurement unit: {unit}.")
			if any(existing_name == name for existing_name, _ in channels):
				raise OSError(f"Windows EMI V2 returned a duplicate channel: {name}.")
			channels.append((name, unit))
			offset = end
		if offset != len(metadata):
			raise OSError("Windows EMI V2 returned trailing or malformed channel metadata.")
		self._channels = channels

	def read_energy_pwh(self) -> int:
		if self._package_channel_index is None or self._version is None:
			raise OSError("Windows EMI package counter is not available.")
		channel_count = len(self._channels) if self._version == _EMI_VERSION_V2 else 1
		data = self._device_io_control(_EMI_IOCTL_MEASUREMENT, channel_count * 16)
		offset = self._package_channel_index * 16
		return int.from_bytes(data[offset : offset + 8], byteorder="little")

	def close(self) -> None:
		if self._handle is not None and self._kernel32 is not None:
			self._kernel32.CloseHandle(self._handle)
			self._handle = None


class WindowsEmiEnergySource:
	"""Capability-gated energy delta source backed by Windows EMI V1."""

	def __init__(
		self,
		reader_factory: Callable[[], _EnergyCounterReader] = _WindowsEmiCounterReader,
	) -> None:
		self._reader_factory = reader_factory
		self._reader: _EnergyCounterReader | None = None
		self._start_energy_pwh: int | None = None
		self._energy_wh: float | None = None
		self._status: TelemetryStatus = "unavailable"
		self._source = "none"
		self._scope = "unavailable"
		self._method = "unavailable"
		self._available_method = "unavailable"
		self._stopped = False

	def start(self) -> None:
		"""Open and validate an EMI source and capture its initial counter."""
		if self._reader is not None or self._stopped or sys.platform != "win32":
			return
		reader: _EnergyCounterReader | None = None
		try:
			reader = self._reader_factory()
			reader.open()
			start_value = reader.read_energy_pwh()
			if isinstance(start_value, bool) or not isinstance(start_value, int) or start_value < 0:
				raise ValueError("Windows EMI returned an invalid starting counter.")
			self._reader = reader
			self._start_energy_pwh = start_value
			self._source = reader.source
			self._scope = reader.scope
			self._method = (
				f"Hardware-backed {reader.source} Intel RAPL package-domain cumulative "
				"energy counter delta; pWh converted to Wh by dividing by 10^12. "
				"Not process-level or whole-laptop/outlet energy; counter wrap is not assumed."
			)
			self._available_method = self._method
		except Exception:
			LOGGER.warning("Windows EMI energy measurement is unavailable.", exc_info=True)
			if reader is not None:
				try:
					reader.close()
				except Exception:
					LOGGER.warning("Could not close the unavailable Windows EMI source.", exc_info=True)
			self._reader = None

	def stop(self) -> None:
		"""Capture and validate the final counter; invalid values stay unavailable."""
		if self._stopped:
			return
		self._stopped = True
		if self._reader is not None:
			try:
				if self._start_energy_pwh is not None:
					self._capture_interval()
				else:
					self._energy_wh = None
					self._status = "unavailable"
					self._method = "unavailable: Windows EMI interval has no valid baseline."
			finally:
				try:
					self._reader.close()
				except Exception:
					LOGGER.warning("Could not close the Windows EMI source cleanly.", exc_info=True)

	def checkpoint(self) -> RunTelemetry:
		"""Finish one counter interval and set the next baseline on the same reader."""
		if self._stopped:
			return RunTelemetry.unavailable()
		if self._reader is None:
			return self.result()
		self._capture_interval(reset_after_failure=True)
		return self.result()

	def _capture_interval(self, *, reset_after_failure: bool = False) -> None:
		reader = self._reader
		start_value = self._start_energy_pwh
		if reader is None or start_value is None:
			self._energy_wh = None
			self._status = "unavailable"
			self._method = "unavailable: Windows EMI interval has no valid baseline."
			return
		try:
			end_value = reader.read_energy_pwh()
			if (
				isinstance(end_value, bool)
				or not isinstance(end_value, int)
				or end_value < 0
			):
				raise ValueError("Windows EMI returned an invalid ending counter.")
			delta_pwh = end_value - start_value
			if delta_pwh < 0:
				raise ValueError("Windows EMI energy counter decreased; wrap is not documented.")
			self._start_energy_pwh = end_value
			self._energy_wh = delta_pwh / _PICO_WATT_HOURS_PER_WATT_HOUR
			self._status = "calculated"
			self._method = self._available_method
		except Exception:
			LOGGER.warning("Windows EMI energy interval is unavailable.", exc_info=True)
			self._energy_wh = None
			self._status = "unavailable"
			self._method = "unavailable: Windows EMI counter delta could not be validated."
			if reset_after_failure:
				self._reset_interval_baseline()

	def _reset_interval_baseline(self) -> None:
		reader = self._reader
		if reader is None:
			self._start_energy_pwh = None
			return
		try:
			value = reader.read_energy_pwh()
			if isinstance(value, bool) or not isinstance(value, int) or value < 0:
				raise ValueError("Windows EMI returned an invalid interval baseline.")
			self._start_energy_pwh = value
		except Exception:
			LOGGER.warning("Could not reset the Windows EMI interval baseline.", exc_info=True)
			self._start_energy_pwh = None

	def result(self) -> RunTelemetry:
		"""Return the energy fields using the shared run telemetry structure."""
		return RunTelemetry(
			energy_wh=self._energy_wh,
			energy_status=self._status,
			energy_source=self._source,
			energy_scope=self._scope,
			energy_method=self._method,
		)
