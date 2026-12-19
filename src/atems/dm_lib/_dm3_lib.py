#!/usr/bin/python
"""Readers for Gatan DigitalMicrograph DM3 and DM4 images."""

################################################################################
## Python script for parsing GATAN DM3 (DigitalMicrograph) files
## --
## based on the DM3_Reader plug-in (v 1.3.4) for ImageJ
## by Greg Jefferis <jefferis@stanford.edu>
## http://rsb.info.nih.gov/ij/plugins/DM3_Reader.html
## --
## Python adaptation: Pierre-Ivan Raynal <raynal@univ-tours.fr>
## http://microscopies.med.univ-tours.fr/
################################################################################

from __future__ import print_function

import sys
import os
import struct

from PIL import Image
import array  # combines with PIL to replace numpy

__all__ = ["DM3", "DM4", "open_dm", "VERSION", "SUPPORTED_DATA_TYPES"]

VERSION = '1.2.TS'  # changed to exclude numpy

debugLevel = 0   # 0=none, 1-3=basic, 4-5=simple, 6-10 verbose

## check for Python version
PY3 = (sys.version_info[0] == 3)

## - adjust for Python3
if PY3:
    # unicode() deprecated in Python 3
    unicode_str = str
else:
    unicode_str = unicode

### utility fuctions ###

### binary data reading functions ###

def readLong(f):
    """Read 4 bytes as integer in file f"""
    read_bytes = f.read(4)
    return struct.unpack('>l', read_bytes)[0]

def readShort(f):
    """Read 2 bytes as integer in file f"""
    read_bytes = f.read(2)
    return struct.unpack('>h', read_bytes)[0]

def readByte(f):
    """Read 1 byte as integer in file f"""
    read_bytes = f.read(1)
    return struct.unpack('>b', read_bytes)[0]

def readBool(f):
    """Read 1 byte as boolean in file f"""
    read_val = readByte(f)
    return (read_val!=0)

def readChar(f):
    """Read 1 byte as char in file f"""
    read_bytes = f.read(1)
    return struct.unpack('c', read_bytes)[0]

def readString(f, len_=1):
    """Read len_ bytes as a string in file f"""
    read_bytes = f.read(len_)
    str_fmt = '>'+str(len_)+'s'
    return struct.unpack( str_fmt, read_bytes )[0]

def readLEShort(f):
    """Read 2 bytes as *little endian* integer in file f"""
    read_bytes = f.read(2)
    return struct.unpack('<h', read_bytes)[0]

def readLELong(f):
    """Read 4 bytes as *little endian* integer in file f"""
    read_bytes = f.read(4)
    return struct.unpack('<l', read_bytes)[0]

def readLEUShort(f):
    """Read 2 bytes as *little endian* unsigned integer in file f"""
    read_bytes = f.read(2)
    return struct.unpack('<H', read_bytes)[0]

def readLEULong(f):
    """Read 4 bytes as *little endian* unsigned integer in file f"""
    read_bytes = f.read(4)
    return struct.unpack('<L', read_bytes)[0]

def readLEFloat(f):
    """Read 4 bytes as *little endian* float in file f"""
    read_bytes = f.read(4)
    return struct.unpack('<f', read_bytes)[0]

def readLEDouble(f):
    """Read 8 bytes as *little endian* double in file f"""
    read_bytes = f.read(8)
    return struct.unpack('<d', read_bytes)[0]


## constants for encoded data types ##
SHORT = 2
LONG = 3
USHORT = 4
ULONG = 5
FLOAT = 6
DOUBLE = 7
BOOLEAN = 8
CHAR = 9
OCTET = 10
STRUCT = 15
STRING = 18
ARRAY = 20

# - association data type <--> reading function
readFunc = {
    SHORT: readLEShort,
    LONG: readLELong,
    USHORT: readLEUShort,
    ULONG: readLEULong,
    FLOAT: readLEFloat,
    DOUBLE: readLEDouble,
    BOOLEAN: readBool,
    CHAR: readChar,
    OCTET: readChar,    # difference with char???
}

## list of image DataTypes ##
dataTypes = {
    0:  'NULL_DATA',
    1:  'SIGNED_INT16_DATA',
    2:  'REAL4_DATA',
    3:  'COMPLEX8_DATA',
    4:  'OBSELETE_DATA',
    5:  'PACKED_DATA',
    6:  'UNSIGNED_INT8_DATA',
    7:  'SIGNED_INT32_DATA',
    8:  'RGB_DATA',
    9:  'SIGNED_INT8_DATA',
    10: 'UNSIGNED_INT16_DATA',
    11: 'UNSIGNED_INT32_DATA',
    12: 'REAL8_DATA',
    13: 'COMPLEX16_DATA',
    14: 'BINARY_DATA',
    15: 'RGB_UINT8_0_DATA',
    16: 'RGB_UINT8_1_DATA',
    17: 'RGB_UINT16_DATA',
    18: 'RGB_FLOAT32_DATA',
    19: 'RGB_FLOAT64_DATA',
    20: 'RGBA_UINT8_0_DATA',
    21: 'RGBA_UINT8_1_DATA',
    22: 'RGBA_UINT8_2_DATA',
    23: 'RGBA_UINT8_3_DATA',
    24: 'RGBA_UINT16_DATA',
    25: 'RGBA_FLOAT32_DATA',
    26: 'RGBA_FLOAT64_DATA',
    27: 'POINT2_SINT16_0_DATA',
    28: 'POINT2_SINT16_1_DATA',
    29: 'POINT2_SINT32_0_DATA',
    30: 'POINT2_FLOAT32_0_DATA',
    31: 'RECT_SINT16_1_DATA',
    32: 'RECT_SINT32_1_DATA',
    33: 'RECT_FLOAT32_1_DATA',
    34: 'RECT_FLOAT32_0_DATA',
    35: 'SIGNED_INT64_DATA',
    36: 'UNSIGNED_INT64_DATA',
    37: 'LAST_DATA',
    }

## supported Data Types
dT_supported = [1, 2, 6, 7, 9, 10, 11, 14]
SUPPORTED_DATA_TYPES = {i: dataTypes[i] for i in dT_supported}

## other constants ##
IMGLIST = "root.ImageList."
OBJLIST = "root.DocumentObjectList."
MAXDEPTH = 64

DEFAULTCHARSET = 'utf-8'
## END constants ##


class DM3(object):
    """DM3 object. """

    ## utility functions
    def _makeGroupString(self):
        tString = str(self._curGroupAtLevelX[0])
        for i in range( 1, self._curGroupLevel+1 ):
            tString += '.{}'.format(self._curGroupAtLevelX[i])
        return tString

    def _makeGroupNameString(self):
        tString = self._curGroupNameAtLevelX[0]
        for i in range( 1, self._curGroupLevel+1 ):
            tString += '.' + str( self._curGroupNameAtLevelX[i] )
        return tString

    def _readTagGroup(self):
        # go down a level
        self._curGroupLevel += 1
        # increment group counter
        self._curGroupAtLevelX[self._curGroupLevel] += 1
        # set number of current tag to -1
        # --- readTagEntry() pre-increments => first gets 0
        self._curTagAtLevelX[self._curGroupLevel] = -1
        if ( debugLevel > 5):
            print("rTG: Current Group Level:", self._curGroupLevel)
        # is the group sorted?
        sorted_ = readByte(self._f)
        isSorted = (sorted_ == 1)
        # is the group open?
        opened = readByte(self._f)
        isOpen = (opened == 1)
        # number of Tags
        nTags = readLong(self._f)
        if ( debugLevel > 5):
            print("rTG: Iterating over the", nTags, "tag entries in this group")
        # read Tags
        for i in range( nTags ):
            self._readTagEntry()
        # go back up one level as reading group is finished
        self._curGroupLevel += -1
        return 1

    def _readTagEntry(self):
        # is data or a new group?
        data = readByte(self._f)
        isData = (data == 21)
        self._curTagAtLevelX[self._curGroupLevel] += 1
        # get tag label if exists
        lenTagLabel = readShort(self._f)
        if ( lenTagLabel != 0 ):
            tagLabel = readString(self._f, lenTagLabel).decode('latin-1')
        else:
            tagLabel = str( self._curTagAtLevelX[self._curGroupLevel] )
        if ( debugLevel > 5):
            print("{}|{}:".format(self._curGroupLevel, self._makeGroupString()),
                  end=' ')
            print("Tag label = "+tagLabel)
        elif ( debugLevel > 1 ):
            print(str(self._curGroupLevel)+": Tag label = "+tagLabel)
        if isData:
            # give it a name
            self._curTagName = self._makeGroupNameString()+"."+tagLabel
            # read it
            self._readTagType()
        else:
            # it is a tag group
            self._curGroupNameAtLevelX[self._curGroupLevel+1] = tagLabel
            self._readTagGroup()  # increments curGroupLevel
        return 1

    def _readTagType(self):
        delim = readString(self._f, 4).decode('latin-1')
        if ( delim != '%%%%' ):
            raise Exception(hex( self._f.tell() )
                            + ": Tag Type delimiter not %%%%")
        nInTag = readLong(self._f)
        self._readAnyData()
        return 1

    def _encodedTypeSize(self, eT):
        # returns the size in bytes of the data type
        if eT == 0:
            width = 0
        elif eT in (BOOLEAN, CHAR, OCTET):
            width = 1
        elif eT in (SHORT, USHORT):
            width = 2
        elif eT in (LONG, ULONG, FLOAT):
            width = 4
        elif eT == DOUBLE:
            width = 8
        else:
            # returns -1 for unrecognised types
            width = -1
        return width

    def _readAnyData(self):
        ## higher level function dispatching to handling data types
        ## to other functions
        # - get Type category (short, long, array...)
        encodedType = readLong(self._f)
        # - calc size of encodedType
        etSize = self._encodedTypeSize(encodedType)
        if ( debugLevel > 5):
            print("rAnD, " + hex( self._f.tell() ) + ":", end=' ')
            print("Tag Type = " + str(encodedType) + ",", end=' ')
            print("Tag Size = " + str(etSize))
        if ( etSize > 0 ):
            self._storeTag( self._curTagName,
                            self._readNativeData(encodedType, etSize) )
        elif ( encodedType == STRING ):
            stringSize = readLong(self._f)
            self._readStringData(stringSize)
        elif ( encodedType == STRUCT ):
            # does not store tags yet
            structTypes = self._readStructTypes()
            self._readStructData(structTypes)
        elif ( encodedType == ARRAY ):
            # does not store tags yet
            # indicates size of skipped data blocks
            arrayTypes = self._readArrayTypes()
            self._readArrayData(arrayTypes)
        else:
            raise Exception("rAnD, " + hex(self._f.tell())
                            + ": Can't understand encoded type")
        return 1

    def _readNativeData(self, encodedType, etSize):
        # reads ordinary data types
        if encodedType in readFunc:
            val = readFunc[encodedType](self._f)
        else:
            raise Exception("rND, " + hex(self._f.tell())
                            + ": Unknown data type " + str(encodedType))
        if ( debugLevel > 3 ):
            print("rND, " + hex(self._f.tell()) + ": " + str(val))
        elif ( debugLevel > 1 ):
            print(val)
        return val

    def _readStringData(self, stringSize):
        # reads string data
        if ( stringSize <= 0 ):
            rString = ""
        else:
            if ( debugLevel > 3 ):
                print("rSD @ " + str(self._f.tell()) + "/" + hex(self._f.tell()) +" :", end=' ')
            rString = readString(self._f, stringSize)
            # /!\ UTF-16 unicode string => convert to Python unicode str
            rString = rString.decode('utf-16-le')
            if ( debugLevel > 3 ):
                print(rString + "   <"  + repr( rString ) + ">")
        if ( debugLevel > 1 ):
            print("StringVal:", rString)
        self._storeTag( self._curTagName, rString )
        return rString

    def _readArrayTypes(self):
        # determines the data types in an array data type
        arrayType = readLong(self._f)
        itemTypes = []
        if ( arrayType == STRUCT ):
            itemTypes = self._readStructTypes()
        elif ( arrayType == ARRAY ):
            itemTypes = self._readArrayTypes()
        else:
            itemTypes.append( arrayType )
        return itemTypes

    def _readArrayData(self, arrayTypes):
        # reads array data

        arraySize = readLong(self._f)

        if ( debugLevel > 3 ):
            print("rArD, " + hex( self._f.tell() ) + ":", end=' ')
            print("Reading array of size = " + str(arraySize))

        itemSize = 0
        encodedType = 0

        for i in range( len(arrayTypes) ):
            encodedType = int( arrayTypes[i] )
            etSize = self._encodedTypeSize(encodedType)
            itemSize += etSize
            if ( debugLevel > 5 ):
                print("rArD: Tag Type = " + str(encodedType) + ",", end=' ')
                print("Tag Size = " + str(etSize))
            ##! readNativeData( encodedType, etSize ) !##

        if ( debugLevel > 5 ):
            print("rArD: Array Item Size = " + str(itemSize))

        bufSize = arraySize * itemSize

        if ( (not self._curTagName.endswith("ImageData.Data"))
                and  ( len(arrayTypes) == 1 )
                and  ( encodedType == USHORT )
                and  ( arraySize < 256 ) ):
            # treat as string
            val = self._readStringData( bufSize )
        else:
            # treat as binary data
            # - store data size and offset as tags
            self._storeTag( self._curTagName + ".Size", bufSize )
            self._storeTag( self._curTagName + ".Offset", self._f.tell() )
            # - skip data w/o reading
            self._f.seek( self._f.tell() + bufSize )

        return 1

    def _readStructTypes(self):
        # analyses data types in a struct

        if ( debugLevel > 3 ):
            print("Reading Struct Types at Pos = " + hex(self._f.tell()))

        structNameLength = readLong(self._f)
        nFields = readLong(self._f)

        if ( debugLevel > 5 ):
            print("nFields = ", nFields)

        if ( nFields > 100 ):
            raise Exception(hex(self._f.tell())+": Too many fields")

        fieldTypes = []
        nameLength = 0
        for i in range( nFields ):
            nameLength = readLong(self._f)
            if ( debugLevel > 9 ):
                print("{}th nameLength = {}".format(i, nameLength))
            fieldType = readLong(self._f)
            fieldTypes.append( fieldType )

        return fieldTypes

    def _readStructData(self, structTypes):
        # reads struct data based on type info in structType
        for i in range( len(structTypes) ):
            encodedType = structTypes[i]
            etSize = self._encodedTypeSize(encodedType)

            if ( debugLevel > 5 ):
                print("Tag Type = " + str(encodedType) + ",", end=' ')
                print("Tag Size = " + str(etSize))

            # get data
            self._readNativeData(encodedType, etSize)

        return 1

    def _storeTag(self, tagName, tagValue):
        # store Tags as list and dict
        # NB: all tag values (and names) stored as unicode objects;
        #     => can then be easily converted to any encoding
        if ( debugLevel == 1 ):
            print(" - storing Tag:")
            print("  -- name:  ", tagName)
            print("  -- value: ", tagValue, type(tagValue))
        # - convert tag value to unicode if not already unicode object
        self._storedTags.append( tagName + " = " + unicode_str(tagValue) )
        self._tagDict[tagName] = unicode_str(tagValue)

    ### END utility functions ###

    def __init__(self, filename, debug=0):
        """DM3 object: parses DM3 file."""

        ## initialize variables ##
        self._debug = debug
        self._outputcharset = DEFAULTCHARSET
        self._filename = filename
        self._chosenImage = 1
        # - track currently read group
        self._curGroupLevel = -1
        self._curGroupAtLevelX = [ 0 for x in range(MAXDEPTH) ]
        self._curGroupNameAtLevelX = [ '' for x in range(MAXDEPTH) ]
        # - track current tag
        self._curTagAtLevelX = [ '' for x in range(MAXDEPTH) ]
        self._curTagName = ''
        # - open file for reading
        self._f = open( self._filename, 'rb' )
        # - create Tags repositories
        self._storedTags = []
        self._tagDict = {}
        try:
            self._parse()
        except BaseException:
            self._f.close()  # e.g. corrupt tags: do not leave the file open
            raise

    def close(self):
        """Close the file. Read Image (or imagedata) first: they read from it."""
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _parse(self):
        isDM3 = True
        ## read header (first 3 4-byte int)
        # get version
        fileVersion = readLong(self._f)
        if ( fileVersion != 3 ):
            isDM3 = False
        # get indicated file size
        fileSize = readLong(self._f)
        # get byte-ordering
        lE = readLong(self._f)
        littleEndian = (lE == 1)
        if not littleEndian:
            isDM3 = False
        # check file header, raise Exception if not DM3
        if not isDM3:
            raise Exception("%s does not appear to be a DM3 file."
                            % os.path.split(self._filename)[1])
        elif self._debug > 0:
            print("%s appears to be a DM3 file" % (self._filename))

        if ( debugLevel > 5 or self._debug > 1):
            print("Header info.:")
            print("- file version:", fileVersion)
            print("- lE:", lE)
            print("- file size:", fileSize, "bytes")

        # set name of root group (contains all data)...
        self._curGroupNameAtLevelX[0] = "root"
        # ... then read it
        self._readTagGroup()
        if self._debug > 0:
            print("-- %s Tags read --" % len(self._storedTags))

        # fetch image characteristics
        tag_root = 'root.ImageList.1'
        self._data_type = int( self.tags["%s.ImageData.DataType" % tag_root] )
        self._im_width = int( self.tags["%s.ImageData.Dimensions.0" % tag_root] )
        self._im_height = int( self.tags["%s.ImageData.Dimensions.1" % tag_root] )
        try:
            self._im_depth = int( self.tags['root.ImageList.1.ImageData.Dimensions.2'] )
        except KeyError:
            self._im_depth = 1        

        if self._debug > 0:
            print("Notice: image size: %sx%s px" % (self._im_width, self._im_height))
            if self._im_depth>1:
                print("Notice: %s image stack" % (self._im_depth))

    @property
    def data_type(self):
        """Returns image DataType."""
        return self._data_type

    @property
    def data_type_str(self):
        """Returns image DataType string."""
        return dataTypes[self._data_type]

    @property
    def width(self):
        """Returns image width (px)."""
        return self._im_width

    @property
    def height(self):
        """Returns image height (px)."""
        return self._im_height

    @property
    def depth(self):
        """Returns image depth (i.e. number of images in stack)."""
        return self._im_depth

    @property
    def size(self):
        """Returns image size (width,height[,depth])."""
        if self._im_depth > 1:
            return (self._im_width, self._im_height, self._im_depth)
        else:
            return (self._im_width, self._im_height)

    @property
    def outputcharset(self):
        """Returns Tag dump/output charset."""
        return self._outputcharset

    @outputcharset.setter
    def outputcharset(self, value):
        """Set Tag dump/output charset."""
        self._outputcharset = value

    @property
    def filename(self):
        """Returns full file path."""
        return self._filename

    @property
    def tags(self):
        """Returns all image Tags."""
        return self._tagDict

    def dumpTags(self, dump_dir='/tmp'):
        """Dumps image Tags in a txt file."""
        dump_file = os.path.join(dump_dir,
                                 os.path.split(self._filename)[1]
                                 + ".tagdump.txt")
        try:
            dumpf = open( dump_file, 'w' )
        except:
            print("Warning: cannot generate dump file.")
        else:
            for tag in self._storedTags:
                dumpf.write( "{}\n".format(tag.encode(self._outputcharset)))
            dumpf.close

    @property
    def info(self):
        """Extracts useful experiment info from DM3 file."""
        # define useful information
        tag_root = 'root.ImageList.1'
        info_keys = {
            'descrip': "%s.Description" % tag_root,
            'acq_date': "%s.ImageTags.DataBar.Acquisition Date" % tag_root,
            'acq_time': "%s.ImageTags.DataBar.Acquisition Time" % tag_root,
            'name': "%s.ImageTags.Microscope Info.Name" % tag_root,
            'micro': "%s.ImageTags.Microscope Info.Microscope" % tag_root,
            'hv': "%s.ImageTags.Microscope Info.Voltage" % tag_root,
            'mag': "%s.ImageTags.Microscope Info.Indicated Magnification" % tag_root,
            'mode': "%s.ImageTags.Microscope Info.Operation Mode" % tag_root,
            'operator': "%s.ImageTags.Microscope Info.Operator" % tag_root,
            'specimen': "%s.ImageTags.Microscope Info.Specimen" % tag_root,
        #    'image_notes': "root.DocumentObjectList.10.Text' # = Image Notes
            }
        # get experiment information
        infoDict = {}
        for key, tag_name in info_keys.items():
            if tag_name in self.tags:
                # tags supplied as Python unicode str; convert to chosen charset
                # (typically latin-1 or utf-8)
                infoDict[key] = self.tags[tag_name].encode(self._outputcharset)
        # return experiment information
        return infoDict

    @property
    def imagedata(self):
        """Extracts image data as a flat list (replaces numpy.array)"""

        # Python array type codes associated to the various image dataTypes
        # Note: 'f' is 32-bit float, 'd' is 64-bit double, 'h' signed 16-bit, etc.
        dT_typecode = {
            1: 'h',       # 16-bit signed integer
            2: 'f',       # 32-bit floating point
            6: 'B',       # 8-bit unsigned integer
            7: 'l',       # 32-bit signed integer
            9: 'b',       # 8-bit signed integer
            10: 'H',      # 16-bit unsigned integer
            11: 'L',      # 32-bit unsigned integer
            14: 'B',      # binary (8-bit unsigned)
            }

        tag_root = 'root.ImageList.1'
        data_offset = int( self.tags["%s.ImageData.Data.Offset" % tag_root] )
        data_size = int( self.tags["%s.ImageData.Data.Size" % tag_root] )
        data_type = self._data_type

        if data_type in dT_typecode:
            self._f.seek( data_offset )
            # Create array and fill with file data
            ima = array.array(dT_typecode[data_type])
            ima.fromfile(self._f, data_size // ima.itemsize)
            
            # Note: array.array is 1D. Reshaping is handled by PIL in the .Image property.
            if data_type == 14:
                ima = [1 if x > 0 else 0 for x in ima]
            return ima
        else:
            raise Exception("Unimplemented DataType")


    @property
    def Image(self):
        """Returns image data as PIL Image"""
        # - '1': 1-bit pixels, black and white, stored as 8-bit pixels
        # - 'L': 8-bit pixels, gray levels
        # - 'I': 32-bit integer pixels
        # - 'F': 32-bit floating point pixels
        dT_modes = {
            1: 'I;16',     # 16-bit LE signed integer
            2: 'F',     # 32-bit LE floating point
            6: 'L',     # 8-bit unsigned integer
            7: 'I',     # 32-bit LE signed integer
            9: 'I;8',     # 8-bit signed integer
            10: 'I;16U',    # 16-bit LE unsigned integer
            11: 'I',    # 32-bit LE unsigned integer
            14: 'L',    # "binary"
            }
        
        tag_root = 'root.ImageList.1'
        data_offset = int( self.tags["%s.ImageData.Data.Offset" % tag_root] )
        data_size = int( self.tags["%s.ImageData.Data.Size" % tag_root] )
        
        self._f.seek(data_offset)
        rawdata = self._f.read(data_size)
        
        # Use Image.frombytes to directly interpret the buffer
        mode = dT_modes[self._data_type]
        # Handle stack height for depth > 1
        total_height = self._im_height * self._im_depth
        
        return Image.frombytes(mode.split(';')[0], (self._im_width, total_height), rawdata, 'raw', mode)


    @property
    def contrastlimits(self):
        """Returns display range (cuts)."""
        tag_root = 'root.DocumentObjectList.0'
        low = int(float(self.tags["%s.ImageDisplayInfo.LowLimit" % tag_root]))
        high = int(float(self.tags["%s.ImageDisplayInfo.HighLimit" % tag_root]))
        cuts = (low, high)
        return cuts

    @property
    def cuts(self):
        """Returns display range (cuts)."""
        return self.contrastlimits

    @property
    def pxsize(self):
        """Returns pixel size and unit."""
        tag_root = 'root.ImageList.1'
        pixel_size = float(
            self.tags["%s.ImageData.Calibrations.Dimension.0.Scale" % tag_root])
        unit = self.tags["%s.ImageData.Calibrations.Dimension.0.Units" %
                         tag_root]
        if unit == u'\xb5m':
            unit = 'micron'
        else:
            unit = unit.encode('ascii')
        if self._debug > 0:
            print("pixel size = %s %s" % (pixel_size, unit))
        return (pixel_size, unit)


    @property
    def tnImage(self):
        """Returns thumbnail as PIL Image."""
        # get thumbnail
        tag_root = 'root.ImageList.0'
        tn_size = int( self.tags["%s.ImageData.Data.Size" % tag_root] )
        tn_offset = int( self.tags["%s.ImageData.Data.Offset" % tag_root] )
        tn_width = int( self.tags["%s.ImageData.Dimensions.0" % tag_root] )
        tn_height = int( self.tags["%s.ImageData.Dimensions.1" % tag_root] )

        if self._debug > 0:
            print("Notice: tn data in %s starts at %s" % (
                os.path.split(self._filename)[1], hex(tn_offset)
                ))
            print("Notice: tn size: %sx%s px" % (tn_width, tn_height))

        if (tn_width*tn_height*4) != tn_size:
            raise Exception("Cannot extract thumbnail from %s"
                            % os.path.split(self._filename)[1])
        else:
            self._f.seek( tn_offset )
            rawdata = self._f.read(tn_size)
            # - read as 32-bit LE unsigned integer
            tn = Image.frombytes( 'F', (tn_width, tn_height), rawdata,
                                   'raw', 'F;32' )
            # - rescale and convert px data
            tn = tn.point(lambda x: x * (1./65536) + 0)
            tn = tn.convert('L')
        # - return image
        return tn

    @property
    def thumbnaildata(self):
        """Fetch thumbnail image data as a flat list"""
        tag_root = 'root.ImageList.0'
        tn_size = int( self.tags["%s.ImageData.Data.Size" % tag_root] )
        tn_offset = int( self.tags["%s.ImageData.Data.Offset" % tag_root] )

        self._f.seek(tn_offset)
        # Thumbnails are typically 4-byte (32-bit) unsigned ints
        tndata = array.array('L')
        tndata.fromfile(self._f, tn_size // 4)
        return [int(x / 65536.) for x in tndata]

    def makePNGThumbnail(self, tn_file=''):
        """Save thumbnail as PNG file."""
        # - cleanup name
        if tn_file == '':
            tn_path = os.path.join('./',
                                   os.path.split(self.filename)[1]+'.tn.png')
        else:
            if os.path.splitext(tn_file)[1] != '.png':
                tn_path = os.path.splitext(tn_file)[0] + '.png'
            else:
                tn_path = tn_file
        # - save tn file
        try:
            self.thumbnail.save(tn_path, 'PNG')
            if self._debug > 0:
                print("Thumbnail saved as '%s'." % tn_path)
        except:
            print("Warning: could not save thumbnail.")


class DM4(object):
    """Small DM4 adapter exposing the image and calibration used by atems.

    DM4 has a different binary header and tag layout from DM3. ncempy parses
    those details while this adapter retains the existing ``Image``/``pxsize``
    interface expected by ``tools.load_dm3``.
    """

    def close(self):
        """No-op: ncempy reads the whole file in __init__ (same interface as DM3)."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __init__(self, filename, debug=0, dataset_index=0):
        try:
            import numpy as np
            from ncempy.io.dm import dmReader
        except ImportError as exc:
            raise ImportError("Reading DM4 files requires ncempy (pip install ncempy).") from exc

        self._filename = os.fspath(filename)
        data = dmReader(self._filename, dSetNum=dataset_index)
        pixels = np.asarray(data["data"])
        if pixels.ndim != 2 or np.iscomplexobj(pixels):
            raise ValueError(
                "Expected a real 2D DM4 image; dataset %s has shape %s and dtype %s."
                % (dataset_index, pixels.shape, pixels.dtype)
            )

        sizes = data.get("pixelSize", [])
        units = data.get("pixelUnit", [])
        if len(sizes) != 2 or len(units) != 2:
            raise ValueError("DM4 image has no usable two-axis spatial calibration.")
        factors = {"m": 1e9, "mm": 1e6, "um": 1e3, "micron": 1e3,
                   "nm": 1.0, "pm": 0.001, "a": 0.1, "å": 0.1,
                   "angstrom": 0.1}
        normalized = []
        for unit in units:
            if isinstance(unit, bytes):
                unit = unit.decode("utf-8")
            normalized.append(str(unit).strip().lower().replace("µ", "u").replace("μ", "u"))
        if any(unit not in factors for unit in normalized):
            raise ValueError("Unsupported DM4 spatial units: %s" % normalized)
        scales_nm = [float(size) * factors[unit]
                     for size, unit in zip(sizes, normalized)]
        if not all(np.isfinite(value) and value > 0 for value in scales_nm):
            raise ValueError("DM4 spatial calibration must be positive and finite.")
        if not np.isclose(scales_nm[0], scales_nm[1], rtol=1e-5, atol=0):
            raise ValueError("Non-square DM4 pixels cannot use one nm/pixel value: %s" % scales_nm)

        self._image = Image.fromarray(pixels)
        self._pxsize = (float(sizes[0]), normalized[0])
        self._tags = data.get("allTags", {})
        if debug:
            print("%s: DM4 image %sx%s, pixel size %s %s"
                  % (self._filename, self.width, self.height, *self._pxsize))

    @property
    def Image(self):
        return self._image

    @property
    def pxsize(self):
        return self._pxsize

    @property
    def filename(self):
        return self._filename

    @property
    def width(self):
        return self._image.width

    @property
    def height(self):
        return self._image.height

    @property
    def size(self):
        return self._image.size

    @property
    def tags(self):
        return self._tags


def open_dm(filename, debug=0):
    """Open a DM3 or DM4 image with a common ``Image``/``pxsize`` interface."""
    suffix = os.path.splitext(os.fspath(filename))[1].lower()
    if suffix == ".dm3":
        return DM3(filename, debug=debug)
    if suffix == ".dm4":
        return DM4(filename, debug=debug)
    raise ValueError("Expected a .dm3 or .dm4 file: %s" % filename)


## MAIN ##
if __name__ == '__main__':
    print("dm3_lib %s" % VERSION)


